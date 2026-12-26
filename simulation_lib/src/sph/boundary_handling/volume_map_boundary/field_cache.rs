//! Content-addressed two-tier cache for [`DiscretizedBoundaryFields`].
//!
//! Building the signed-distance field and the volume map of a boundary mesh
//! (Gauss–Legendre quadrature per node) dominates setup cost. Both fields are
//! a pure function of
//!
//! * the transformed `TriMesh` exactly as handed to
//!   [`DiscretizedBoundaryFields::new`] (which already bakes mesh content,
//!   scale, and for static boundaries also translation/rotation, and for
//!   dynamic boundaries the center-of-mass recentering),
//! * whether the mesh faces inward (`faces_inward`, selecting the spatial
//!   padding of the SDF domain),
//! * the serendipity cell size `dx`,
//! * the kernel support radius `h` (sizes both padding bands and the
//!   extension function),
//! * the volume-map quadrature degree, and
//! * the format version salt (see [`FIELD_CACHE_FORMAT_VERSION`]).
//!
//! So a content hash over exactly those inputs identifies the result, and two
//! identical objects in a scene (same mesh and scale ⇒ same recentered
//! trimesh ⇒ same hash) hit the same entry:
//!
//! * **Memory tier** — a map from digest to `Arc<DiscretizedBoundaryFields>`
//!   inside each `VolumeMapBoundary`: the second identical object shares the
//!   first one's fields without any disk I/O or rebuild.
//! * **Disk tier** (optional, configured via the `volume_map_cache` parameter
//!   key) — one bincode file per digest under the configured directory:
//!   across process restarts, parameter sweeps and identical scenes, fields
//!   are loaded instead of rebuilt. A disk entry taken from the cache is a
//!   bit-for-bit copy of the values a cold build would have produced, so a
//!   warm start reproduces the cold-start simulation exactly.
//!
//! Correctness never relies on the digest: every cache file stores the full
//! canonical key bytes and any mismatch (hash collision, format change,
//! bincode upgrade, interrupted write) degrades to a cache miss and a rebuild
//! — the cache is fail-closed by construction.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bincode::{Decode, Encode};
use parry3d_f64::shape::TriMesh;

use crate::utilities::discretization::{
    CubicSerendipityDiscretization, CubicSerendipityDiscretizationSnapshot, DiscretizationError,
};

use super::DiscretizedBoundaryFields;

/// Version salt folded into every cache key.
///
/// Bump this whenever anything that influences the field values changes, in
/// particular:
///
/// * the serendipity shape functions, node layout or pruning in
///   `CubicSerendipityDiscretization::new`,
/// * the padding/window constants of the field construction in
///   `DiscretizedBoundaryFields::new` (`BOUNDARY_SIGNED_DISTANCE_POSITIVE_MARGIN`,
///   `BOUNDARY_SIGNED_DISTANCE_NEGATIVE_MARGIN`, the
///   `BOUNDARY_SIGNED_DISTANCE_NEGATIVE_MARGIN * h + dx / 6` volume-map padding),
/// * `cubic_extension_fn` / `SDFnWrapper::volume` (the integrand and its
///   early-outs) or the `CubicBSpline3D` kernel shape they use,
/// * an upgrade of `parry3d-f64` (its exact signed distances feed the SDF),
/// * or the layout of [`CacheEntry`] / the file format itself.
///
/// Forgetting the bump cannot cause a *wrong* hit on one machine across a
/// code change — but it would silently reuse entries a stricter discipline
/// would have invalidated, so treat the list above as part of the change
/// checklist for those code sites.
const FIELD_CACHE_FORMAT_VERSION: u32 = 2;

/// Magic prefix of cache files, guards against reading unrelated files that
/// happen to sit in the cache directory.
const CACHE_FILE_MAGIC: u64 = u64::from_le_bytes(*b"VMFLDCCH");

/// File extension of cache entries (content: bincode-encoded [`CacheEntry`]).
const CACHE_FILE_EXTENSION: &str = "vmfields";

/// One on-disk cache entry: the two discretizations plus everything needed to
/// decide *exactly* whether this entry was produced from the inputs the
/// caller is currently asking about.
///
/// `signed_distance_field` and `volume_map` are only ever interpreted when
/// `magic`, `version` and `key_bytes` all match the request.
#[derive(Debug, Clone, Encode, Decode)]
struct CacheEntry {
    magic: u64,
    version: u32,
    /// Canonical key bytes the entry was built from (see [`canonical_key`]);
    /// compared byte-for-byte against the requesting key.
    key_bytes: Vec<u8>,
    signed_distance_field: CubicSerendipityDiscretizationSnapshot,
    volume_map: CubicSerendipityDiscretizationSnapshot,
}

/// Canonical, self-describing byte sequence of all cache-relevant inputs.
///
/// Domain-separated and length-prefixed so that no two distinct input tuples
/// can produce the same bytes. Floats are hashed via `to_bits` (little-endian
/// byte order): a value drift below bit level can never reuse an entry.
fn canonical_key(
    trimesh: &TriMesh,
    faces_inward: bool,
    dx: f64,
    kernel_support_radius: f64,
    volume_map_quadrature_degree: usize,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&CACHE_FILE_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&FIELD_CACHE_FORMAT_VERSION.to_le_bytes());
    bytes.push(u8::from(faces_inward));
    bytes.extend_from_slice(&dx.to_bits().to_le_bytes());
    bytes.extend_from_slice(&kernel_support_radius.to_bits().to_le_bytes());
    bytes.extend_from_slice(&(volume_map_quadrature_degree as u64).to_le_bytes());

    let vertices = trimesh.vertices();
    let indices = trimesh.indices();
    bytes.extend_from_slice(&(vertices.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(indices.len() as u64).to_le_bytes());
    for v in vertices {
        // parry3d-f64's vertex type is a glam vector: x/y/z are plain f64
        // fields exposing glam's IEEE-754 bit patterns.
        bytes.extend_from_slice(&v.x.to_bits().to_le_bytes());
        bytes.extend_from_slice(&v.y.to_bits().to_le_bytes());
        bytes.extend_from_slice(&v.z.to_bits().to_le_bytes());
    }
    for tri in indices {
        bytes.extend_from_slice(&tri[0].to_le_bytes());
        bytes.extend_from_slice(&tri[1].to_le_bytes());
        bytes.extend_from_slice(&tri[2].to_le_bytes());
    }
    bytes
}

/// blake3 digest of the canonical key bytes — the lookup index for both cache
/// tiers and the on-disk file name.
fn digest_of(key_bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(key_bytes).as_bytes()
}

/// Two-tier cache: in-`VolumeMapBoundary` `Arc` sharing for identical objects
/// of one scene, plus optional persistence under a configured directory.
///
/// The disk directory is configured via
/// [`VmParameters::cache_dir`](super::VmParameters) before any boundary is
/// added (the `BoundaryHandling::configure` contract).
///
/// All disk failures (unwritable directory, corrupt or foreign files) are
/// non-fatal: they warn and degrade to a rebuild. A *build* failure (in
/// particular `DiscretizationError::Interrupted` from a cancelled setup) is
/// propagated to the caller and never cached.
///
/// `Clone` (demanded by the `BoundaryHandling` trait) shares the cached
/// fields: the memory tier holds `Arc`s, so a cloned handling sees identical
/// entries without duplicating field data.
#[derive(Debug, Default, Clone)]
pub(crate) struct FieldCache {
    /// Directory for the disk tier; `None` = memory tier only.
    dir: Option<PathBuf>,
    /// Memory tier. The full key is stored alongside the `Arc` so that even a
    /// 256-bit digest collision between differing keys resolves correctly.
    memory: HashMap<[u8; 32], (Vec<u8>, Arc<DiscretizedBoundaryFields>)>,
}

impl FieldCache {
    /// Sets/updates the disk-tier directory (`None` disables persistence).
    ///
    /// Already-cached memory entries stay valid: keys never depend on the
    /// directory.
    pub(crate) fn set_dir(&mut self, dir: Option<PathBuf>) {
        self.dir = dir;
    }

    /// Returns the discretized fields for
    /// `(trimesh, faces_inward, dx, h, quadrature)`: from the memory tier,
    /// else from the disk tier, else freshly built (and then inserted into
    /// both tiers).
    ///
    /// A cache hit reports progress `1.0` once so setup progress bars stay
    /// monotonic; a `false` return from the callback is honored as a
    /// cancellation exactly like on the build path.
    pub(crate) fn get_or_build(
        &mut self,
        trimesh: &TriMesh,
        faces_inward: bool,
        dx: f64,
        kernel_support_radius: f64,
        volume_map_quadrature_degree: usize,
        progress_cb: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<Arc<DiscretizedBoundaryFields>, DiscretizationError> {
        let key = canonical_key(
            trimesh,
            faces_inward,
            dx,
            kernel_support_radius,
            volume_map_quadrature_degree,
        );
        let digest = digest_of(&key);

        // Tier 1: in-memory.
        if let Some((stored_key, fields)) = self.memory.get(&digest) {
            if stored_key.as_slice() == key.as_slice() {
                if let Some(cb) = progress_cb
                    && !cb(1.0)
                {
                    return Err(DiscretizationError::Interrupted);
                }
                return Ok(Arc::clone(fields));
            }
            // Digest collision between differing keys: rebuild below and
            // replace the entry afterwards (last key wins).
            #[cfg(feature = "logging")]
            tracing::warn!("field-cache digest collision; rebuilding entry");
        }

        // Tier 2: on-disk.
        if let Some(dir) = self.dir.as_deref()
            && let Some(entry) = load_entry(&cache_file_path(dir, &digest))
            && entry.magic == CACHE_FILE_MAGIC
            && entry.version == FIELD_CACHE_FORMAT_VERSION
            && entry.key_bytes == key
        {
            let fields = Arc::new(DiscretizedBoundaryFields {
                signed_distance_field: CubicSerendipityDiscretization::from_snapshot(
                    entry.signed_distance_field,
                ),
                volume_map: CubicSerendipityDiscretization::from_snapshot(entry.volume_map),
            });
            #[cfg(feature = "logging")]
            tracing::info!("volume-map field cache hit");
            if let Some(cb) = progress_cb
                && !cb(1.0)
            {
                return Err(DiscretizationError::Interrupted);
            }
            self.memory.insert(digest, (key, Arc::clone(&fields)));
            return Ok(fields);
        }

        // Tier 3: fresh build.
        let fields = Arc::new(DiscretizedBoundaryFields::new(
            trimesh,
            faces_inward,
            dx,
            kernel_support_radius,
            volume_map_quadrature_degree,
            progress_cb,
        )?);
        if let Some(dir) = self.dir.as_deref()
            && let Err(e) = store_entry(dir, &digest, &key, &fields)
        {
            #[cfg(feature = "logging")]
            tracing::warn!("failed to store volume-map field cache entry: {e}");
            // `e` is only consumed by the warning above in `logging` builds.
            #[cfg(not(feature = "logging"))]
            let _ = e;
        }
        self.memory.insert(digest, (key, fields.clone()));
        Ok(fields)
    }
}

/// File name of the disk-tier entry for `digest`.
fn cache_file_path(dir: &Path, digest: &[u8; 32]) -> PathBuf {
    dir.join(format!("{}.{}", hex_digest(digest), CACHE_FILE_EXTENSION))
}

/// Loads and decodes a cache entry; `None` on any failure (missing file,
/// unreadable, truncated, in a foreign format).
///
/// A decode failure logs a warning: an existing-but-unreadable file is worth
/// knowing about, in contrast to a plain miss.
fn load_entry(path: &Path) -> Option<CacheEntry> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            #[cfg(feature = "logging")]
            tracing::warn!(path = %path.display(), error = %e, "volume-map field cache file unreadable");
            // `e` is only consumed by the warning above in `logging` builds.
            #[cfg(not(feature = "logging"))]
            let _ = e;
            return None;
        }
    };
    match bincode::decode_from_slice(&bytes, bincode::config::standard()) {
        Ok((entry, _)) => Some(entry),
        Err(e) => {
            #[cfg(feature = "logging")]
            tracing::warn!(path = %path.display(), error = %e, "volume-map field cache file corrupt or foreign");
            // `e` is only consumed by the warning above in `logging` builds.
            #[cfg(not(feature = "logging"))]
            let _ = e;
            None
        }
    }
}

/// Encodes and writes a cache entry atomically (temp file + rename), so an
/// interrupted setup or a concurrently running simulation can never leave a
/// half-written entry behind. Concurrent writers of colliding content simply
/// race; readers always see a complete file.
fn store_entry(
    dir: &Path,
    digest: &[u8; 32],
    key: &[u8],
    fields: &DiscretizedBoundaryFields,
) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("creating cache dir {}: {e}", dir.display()))?;

    let entry = CacheEntry {
        magic: CACHE_FILE_MAGIC,
        version: FIELD_CACHE_FORMAT_VERSION,
        key_bytes: key.to_vec(),
        signed_distance_field: fields.signed_distance_field.to_snapshot(),
        volume_map: fields.volume_map.to_snapshot(),
    };
    let bytes = bincode::encode_to_vec(&entry, bincode::config::standard())
        .map_err(|e| format!("encoding cache entry: {e}"))?;

    let final_path = cache_file_path(dir, digest);
    let tmp_path = unique_tmp_path(dir, digest);
    std::fs::write(&tmp_path, bytes)
        .and_then(|()| std::fs::rename(&tmp_path, &final_path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("write/rename {}: {e}", final_path.display())
        })
}

/// Path of the temporary file used during an atomic cache write. The process
/// id plus a global counter keeps concurrent writers (including parallel
/// tests) from clobbering each other's temp files.
fn unique_tmp_path(dir: &Path, digest: &[u8; 32]) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(
        "{}.tmp.{}.{}",
        hex_digest(digest),
        std::process::id(),
        unique
    ))
}

/// Lowercase hex of a 32-byte digest.
fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

#[cfg(test)]
mod tests {
    use parry3d_f64::math::Vec3;
    use parry3d_f64::shape::TriMeshFlags;

    use super::*;

    /// Outward-facing cube; `offset` shifts every vertex so key differences
    /// of translated instances can be probed without relying on any parry
    /// mutation API.
    fn cube_trimesh(side: f64, offset: [f64; 3]) -> TriMesh {
        let s = side / 2.0;
        let positions: Vec<Vec3> = [
            [s, s, s],
            [s, s, -s],
            [s, -s, s],
            [s, -s, -s],
            [-s, s, s],
            [-s, s, -s],
            [-s, -s, s],
            [-s, -s, -s],
        ]
        .iter()
        .map(|&[x, y, z]| Vec3::new(x + offset[0], y + offset[1], z + offset[2]))
        .collect();
        let indices: Vec<[u32; 3]> = vec![
            [4, 2, 0],
            [2, 7, 3],
            [6, 5, 7],
            [1, 7, 5],
            [0, 3, 1],
            [4, 1, 5],
            [4, 6, 2],
            [2, 6, 7],
            [6, 4, 5],
            [1, 3, 7],
            [0, 2, 3],
            [4, 0, 1],
        ];
        TriMesh::with_flags(
            positions,
            indices,
            TriMeshFlags::ORIENTED
                | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                | TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .expect("valid cube mesh")
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("vm_field_cache_{label}_{}", nanosecond_suffix()));
        std::fs::create_dir_all(&dir).expect("failed to create temp dir");
        dir
    }

    /// Unique across threads and repeated `cargo test` runs (pid + counter
    /// + wall clock).
    fn nanosecond_suffix() -> u128 {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
            ^ (u128::from(std::process::id()) << 64)
            ^ u128::from(n)
    }

    /// The shared (dx, h, quadrature) tuple of all tests below: coarse on
    /// purpose so even a full *build* through [`FieldCache::get_or_build`]
    /// stays test-fast.
    const TEST_DX: f64 = 0.9;
    const TEST_H: f64 = 0.2;
    const TEST_QUAD: usize = 2;

    fn test_key() -> Vec<u8> {
        canonical_key(
            &cube_trimesh(2.0, [0.0; 3]),
            false,
            TEST_DX,
            TEST_H,
            TEST_QUAD,
        )
    }

    // ─── canonical key ────────────────────────────────────────────

    #[test]
    fn canonical_key_is_stable_for_identical_input() {
        let a = canonical_key(
            &cube_trimesh(2.0, [0.0; 3]),
            false,
            TEST_DX,
            TEST_H,
            TEST_QUAD,
        );
        let b = canonical_key(
            &cube_trimesh(2.0, [0.0; 3]),
            false,
            TEST_DX,
            TEST_H,
            TEST_QUAD,
        );
        assert_eq!(a, b);

        let da = digest_of(&a);
        let db = digest_of(&b);
        assert_eq!(da, db);
    }

    #[test]
    fn canonical_key_distinguishes_every_relevant_input() {
        let base = canonical_key(
            &cube_trimesh(2.0, [0.0; 3]),
            false,
            TEST_DX,
            TEST_H,
            TEST_QUAD,
        );

        // geometry
        assert_ne!(
            canonical_key(
                &cube_trimesh(4.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD
            ),
            base
        );
        assert_ne!(
            canonical_key(
                &cube_trimesh(2.0, [1.0, 0.0, 0.0]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD
            ),
            base
        );

        // orientation flag
        assert_ne!(
            canonical_key(
                &cube_trimesh(2.0, [0.0; 3]),
                true,
                TEST_DX,
                TEST_H,
                TEST_QUAD
            ),
            base
        );

        // numerics
        assert_ne!(
            canonical_key(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX + f64::EPSILON,
                TEST_H,
                TEST_QUAD
            ),
            base,
        );
        assert_ne!(
            canonical_key(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H * 1.1,
                TEST_QUAD
            ),
            base
        );
        assert_ne!(
            canonical_key(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD + 1
            ),
            base
        );
    }

    // ─── in-memory tier ───────────────────────────────────────────

    #[test]
    fn identical_meshes_share_one_arc_in_memory() {
        let mut cache = FieldCache::default();
        let fields = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        let fields_again = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        assert!(
            Arc::ptr_eq(&fields, &fields_again),
            "second identical object must reuse the first one's fields"
        );
    }

    #[test]
    fn differing_geometry_gets_its_own_entry() {
        let mut cache = FieldCache::default();
        let a = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        let b = cache
            .get_or_build(
                &cube_trimesh(4.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
    }

    // ─── progress callback contract ───────────────────────────────

    #[test]
    fn cache_hit_reports_full_progress_exactly_once() {
        let mut cache = FieldCache::default();
        cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();

        let calls = std::cell::RefCell::new(Vec::new());
        let mut cb = |p: f32| {
            calls.borrow_mut().push(p);
            true
        };
        cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                Some(&mut cb),
            )
            .unwrap();
        assert_eq!(*calls.borrow(), vec![1.0f32]);
    }

    #[test]
    fn cache_hit_honors_cancellation() {
        let mut cache = FieldCache::default();
        cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();

        let mut cb = |_p: f32| false;
        let result = cache.get_or_build(
            &cube_trimesh(2.0, [0.0; 3]),
            false,
            TEST_DX,
            TEST_H,
            TEST_QUAD,
            Some(&mut cb),
        );
        assert!(matches!(result, Err(DiscretizationError::Interrupted)));
    }

    // ─── disk tier round-trip and robustness ──────────────────────

    #[test]
    fn disk_round_trip_reproduces_fields_exactly() {
        let dir = unique_temp_dir("round_trip");

        let probe_points = [
            nalgebra::Point3::new(1.05, 0.0, 0.0),
            nalgebra::Point3::new(0.5, 0.5, 0.5),
            // Near the cube's corner region: outside the solid but close
            // enough to the surface to be inside the SDF's padding band
            // (a point beyond the domain would rightly fail with
            // `OutOfBounds` in both the cold and the warm field).
            nalgebra::Point3::new(1.2, 1.2, 0.0),
            nalgebra::Point3::new(0.0, 0.0, 0.86),
        ];

        // Cold build with disk tier enabled (writes the entry).
        let mut cold = FieldCache::default();
        cold.set_dir(Some(dir.clone()));
        let cold_fields = cold
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();

        // Warm load in a fresh cache instance (empty memory tier).
        let mut warm = FieldCache::default();
        warm.set_dir(Some(dir.clone()));
        let warm_fields = warm
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();

        for &p in &probe_points {
            let cold_sd = cold_fields.signed_distance_field.function(&p).unwrap();
            let warm_sd = warm_fields.signed_distance_field.function(&p).unwrap();
            assert_eq!(cold_sd, warm_sd, "SDF at {p:?} must be bit-identical");
            let cold_vm = cold_fields.volume_map.function(&p).unwrap();
            let warm_vm = warm_fields.volume_map.function(&p).unwrap();
            assert_eq!(
                cold_vm, warm_vm,
                "volume map at {p:?} must be bit-identical"
            );
        }

        // Structure equality of the snapshots too.
        assert_eq!(
            cold_fields.signed_distance_field.to_snapshot(),
            warm_fields.signed_distance_field.to_snapshot()
        );
        assert_eq!(
            cold_fields.volume_map.to_snapshot(),
            warm_fields.volume_map.to_snapshot()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_cache_file_degrades_to_rebuild() {
        let dir = unique_temp_dir("corrupt");
        let mut cache = FieldCache::default();
        cache.set_dir(Some(dir.clone()));
        let fields = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        let path = cache_file_path(&dir, &digest_of(&test_key()));

        // Truncate the entry mid-file.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();

        let mut fresh = FieldCache::default();
        fresh.set_dir(Some(dir.clone()));
        let rebuilt = fresh
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        // Rebuild yields the same content as the pre-corruption build.
        assert_eq!(
            fields.signed_distance_field.to_snapshot(),
            rebuilt.signed_distance_field.to_snapshot()
        );
        // And the overwritten entry is complete again.
        assert!(std::fs::read(&path).unwrap().len() >= bytes.len());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn foreign_version_cache_file_is_rejected() {
        let dir = unique_temp_dir("foreign_version");
        let mut cache = FieldCache::default();
        cache.set_dir(Some(dir.clone()));
        let fields = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        let path = cache_file_path(&dir, &digest_of(&test_key()));

        // Tamper with the version field of the stored entry.
        let (mut entry, _): (CacheEntry, usize) =
            bincode::decode_from_slice(&std::fs::read(&path).unwrap(), bincode::config::standard())
                .unwrap();
        entry.version += 1;
        std::fs::write(
            &path,
            bincode::encode_to_vec(&entry, bincode::config::standard()).unwrap(),
        )
        .unwrap();

        let mut fresh = FieldCache::default();
        fresh.set_dir(Some(dir.clone()));
        let rebuilt = fresh
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        assert_eq!(
            fields.signed_distance_field.to_snapshot(),
            rebuilt.signed_distance_field.to_snapshot()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unwritable_cache_dir_degrades_to_rebuild() {
        // `get_or_build` must not fail when the cache directory cannot be
        // created: `/dev/null/vm_field_cache` is never a creatable directory.
        let mut cache = FieldCache::default();
        cache.set_dir(Some(PathBuf::from("/dev/null/vm_field_cache")));
        let fields = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        // The memory tier still holds the built entry.
        let fields_again = cache
            .get_or_build(
                &cube_trimesh(2.0, [0.0; 3]),
                false,
                TEST_DX,
                TEST_H,
                TEST_QUAD,
                None,
            )
            .unwrap();
        assert!(Arc::ptr_eq(&fields, &fields_again));
    }

    // ─── snapshot round-trip of the discretization itself ─────────

    #[test]
    fn snapshot_round_trip_preserves_evaluation_bit_exactly() {
        let mesh = cube_trimesh(2.0, [0.0; 3]);
        let fields =
            DiscretizedBoundaryFields::new(&mesh, false, TEST_DX, TEST_H, TEST_QUAD, None).unwrap();
        let restored = CubicSerendipityDiscretization::from_snapshot(
            fields.signed_distance_field.to_snapshot(),
        );

        for p in [
            nalgebra::Point3::new(0.3, -0.4, 0.5),
            nalgebra::Point3::new(0.0, 0.9, 0.1),
        ] {
            assert_eq!(
                restored.function(&p).unwrap(),
                fields.signed_distance_field.function(&p).unwrap()
            );
            assert_eq!(
                restored.gradient(&p).unwrap(),
                fields.signed_distance_field.gradient(&p).unwrap()
            );
        }
    }
}
