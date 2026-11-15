mod bvh_broad_phase;
mod naive_broad_phase;

pub use bvh_broad_phase::BvhBroadPhase;
pub use naive_broad_phase::NaiveBroadPhase;

use nalgebra::{Point3, Vector3};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub enum BroadPhaseCDVariant {
    BvhBroadPhase,
    NaiveBroadPhase,
}

/// Broad-phase collision detection. The index of a proxy corresponds to the body index.
pub trait BroadPhaseCD: Default + Clone + Send + Sync {
    /// Builds (if necessary) and queries in one call.
    fn colliding_pairs<V: BoundingVolume>(
        &mut self,
        proxies: &[BroadPhaseProxy<V>],
    ) -> Vec<(usize, usize)>;
}

/// Information the broad phase has to know about a body.
#[derive(Debug, Clone)]
pub struct BroadPhaseProxy<V> {
    pub bounding_volume: V,
    pub is_dynamic: bool,
}

/// Abstract Bounding Volume (AABB, Sphere, OBB, k-DOP, ...).
pub trait BoundingVolume: Clone + Send + Sync {
    fn overlaps(&self, other: &Self) -> bool;
    fn intersection(&self, other: &Self) -> Option<Self>;
    /// Kleinstes Volumen, das beide enthält (für BVH-Aufbau)
    fn merged(&self, other: &Self) -> Self;
    /// Für Split-Heuristiken
    fn center(&self) -> Point3<f64>;
    /// z. B. Oberfläche für SAH
    fn cost(&self) -> f64;
}

#[derive(Debug, Clone)]
pub struct WorldAABB {
    pub min: Point3<f64>,
    pub max: Point3<f64>,
}

impl BoundingVolume for WorldAABB {
    fn overlaps(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    fn intersection(&self, other: &Self) -> Option<Self> {
        let min = Point3::new(
            self.min.x.max(other.min.x),
            self.min.y.max(other.min.y),
            self.min.z.max(other.min.z),
        );
        let max = Point3::new(
            self.max.x.min(other.max.x),
            self.max.y.min(other.max.y),
            self.max.z.min(other.max.z),
        );
        (min.x <= max.x && min.y <= max.y && min.z <= max.z).then_some(Self { min, max })
    }

    fn merged(&self, o: &Self) -> Self {
        Self {
            min: Point3::new(
                self.min.x.min(o.min.x),
                self.min.y.min(o.min.y),
                self.min.z.min(o.min.z),
            ),
            max: Point3::new(
                self.max.x.max(o.max.x),
                self.max.y.max(o.max.y),
                self.max.z.max(o.max.z),
            ),
        }
    }

    fn center(&self) -> Point3<f64> {
        nalgebra::center(&self.min, &self.max)
    }

    fn cost(&self) -> f64 {
        let d: Vector3<f64> = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }
}
