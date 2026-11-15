use nalgebra::Point3;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::collision_detection::{BoundingVolume, BroadPhaseCD, BroadPhaseProxy};

/// Stateless: the tree is built per call, so one type works with any `BoundingVolume`.
#[derive(Debug, Default, Clone)]
pub struct BvhBroadPhase;

impl BroadPhaseCD for BvhBroadPhase {
    fn colliding_pairs<V: BoundingVolume>(
        &mut self,
        proxies: &[BroadPhaseProxy<V>],
    ) -> Vec<(usize, usize)> {
        Bvh::build(proxies).colliding_pairs()
    }
}

#[derive(Debug, Clone, Copy)]
enum NodeKind {
    Leaf { proxy: usize },
    Inner { left: usize, right: usize },
}

struct BvhNode<V> {
    bounding_volume: V,
    /// Largest proxy index in this subtree (lets queries skip subtrees with only smaller indices).
    max_index: usize,
    /// At least one dynamic body in this subtree (lets static bodies skip static-only subtrees).
    has_dynamic: bool,
    kind: NodeKind,
}

/// Top-down built BVH over borrowed proxies. Nodes are stored in post-order,
/// so the root is the last node.
struct Bvh<'a, V> {
    proxies: &'a [BroadPhaseProxy<V>],
    nodes: Vec<BvhNode<V>>,
}

impl<'a, V: BoundingVolume> Bvh<'a, V> {
    fn build(proxies: &'a [BroadPhaseProxy<V>]) -> Self {
        let n = proxies.len();
        let mut bvh = Self {
            proxies,
            nodes: Vec::with_capacity((2 * n).saturating_sub(1)),
        };
        if n > 0 {
            let centers: Vec<Point3<f64>> =
                proxies.iter().map(|p| p.bounding_volume.center()).collect();
            let mut ids: Vec<usize> = (0..n).collect();
            bvh.build_node(&centers, &mut ids);
        }
        bvh
    }

    /// Builds the subtree over `ids` and returns the index of its root node.
    fn build_node(&mut self, centers: &[Point3<f64>], ids: &mut [usize]) -> usize {
        if let [id] = *ids {
            let proxy = &self.proxies[id];
            self.nodes.push(BvhNode {
                bounding_volume: proxy.bounding_volume.clone(),
                max_index: id,
                has_dynamic: proxy.is_dynamic,
                kind: NodeKind::Leaf { proxy: id },
            });
            return self.nodes.len() - 1;
        }

        // Bounds of the centroids -> split along the longest axis.
        let mut lo = centers[ids[0]].coords;
        let mut hi = lo;
        for &id in ids.iter() {
            let c = centers[id].coords;
            lo = lo.inf(&c);
            hi = hi.sup(&c);
        }
        let axis = (hi - lo).imax();

        // Median split (also well-behaved if all centroids coincide).
        let mid = ids.len() / 2;
        ids.select_nth_unstable_by(mid, |&a, &b| centers[a][axis].total_cmp(&centers[b][axis]));
        let (left_ids, right_ids) = ids.split_at_mut(mid);

        let left = self.build_node(centers, left_ids);
        let right = self.build_node(centers, right_ids);

        let (l, r) = (&self.nodes[left], &self.nodes[right]);
        let node = BvhNode {
            bounding_volume: l.bounding_volume.merged(&r.bounding_volume),
            max_index: l.max_index.max(r.max_index),
            has_dynamic: l.has_dynamic || r.has_dynamic,
            kind: NodeKind::Inner { left, right },
        };
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Appends all partners `j > i` of proxy `i` to `out`. `stack` is reusable scratch memory.
    fn query(&self, i: usize, out: &mut Vec<(usize, usize)>, stack: &mut Vec<usize>) {
        let Some(root) = self.nodes.len().checked_sub(1) else {
            return;
        };
        let me = &self.proxies[i];

        stack.clear();
        stack.push(root);
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if node.max_index <= i
                || (!me.is_dynamic && !node.has_dynamic)
                || !node.bounding_volume.overlaps(&me.bounding_volume)
            {
                continue;
            }
            match node.kind {
                // For a leaf, max_index == proxy index, so proxy > i is already guaranteed.
                NodeKind::Leaf { proxy } => out.push((i, proxy)),
                NodeKind::Inner { left, right } => {
                    stack.push(left);
                    stack.push(right);
                }
            }
        }
    }

    fn colliding_pairs(&self) -> Vec<(usize, usize)> {
        let n = self.proxies.len();

        #[cfg(not(feature = "parallel"))]
        let mut pairs = {
            let mut out = Vec::new();
            let mut stack = Vec::new();
            for i in 0..n {
                self.query(i, &mut out, &mut stack);
            }
            out
        };

        #[cfg(feature = "parallel")]
        let mut pairs: Vec<(usize, usize)> = (0..n)
            .into_par_iter()
            .fold(
                || (Vec::new(), Vec::new()),
                |(mut out, mut stack), i| {
                    self.query(i, &mut out, &mut stack);
                    (out, stack)
                },
            )
            .map(|(out, _)| out)
            .flatten()
            .collect();

        // Deterministic order, independent of tree layout and thread scheduling.
        pairs.sort_unstable();
        pairs
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;

    use super::*;
    use crate::collision_detection::{NaiveBroadPhase, WorldAABB};

    fn random_proxies(n: usize, seed: u64) -> Vec<BroadPhaseProxy<WorldAABB>> {
        // small LCG, no `rand` dependency needed
        let mut s = seed;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f64) / ((1u64 << 31) as f64)
        };
        (0..n)
            .map(|_| {
                let min = Point3::new(next() * 10., next() * 10., next() * 10.);
                let max = min + Vector3::new(next() * 2., next() * 2., next() * 2.);
                BroadPhaseProxy {
                    bounding_volume: WorldAABB { min, max },
                    is_dynamic: next() < 0.5,
                }
            })
            .collect()
    }

    #[test]
    fn bvh_matches_naive_broad_phase() {
        for (n, seed) in [(0, 1), (1, 2), (2, 3), (17, 4), (200, 5)] {
            let proxies = random_proxies(n, seed);

            let mut expected = NaiveBroadPhase::default().colliding_pairs(&proxies);
            expected.sort_unstable();

            assert_eq!(
                BvhBroadPhase::default().colliding_pairs(&proxies),
                expected,
                "n = {n}"
            );
        }
    }
}
