use crate::collision_detection::{BoundingVolume, BroadPhaseCD, BroadPhaseProxy};
use crate::iteration::flat_collect;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// O(n²) variant.
#[derive(Debug, Default, Clone)]
pub struct NaiveBroadPhase {}

impl BroadPhaseCD for NaiveBroadPhase {
    fn colliding_pairs<V: BoundingVolume>(
        &mut self,
        proxies: &[BroadPhaseProxy<V>],
    ) -> Vec<(usize, usize)> {
        flat_collect!(
            ref [proxies],
            ref [],
            |i, p_i, pairs| {
                for (j, p_j) in proxies.iter().enumerate().skip(i + 1) {
                    if !p_i.is_dynamic && !p_j.is_dynamic {
                        continue;
                    }
                    if p_i.bounding_volume.overlaps(&p_j.bounding_volume) {
                        pairs.push((i, j));
                    }
                }
            }
        )
    }
}
