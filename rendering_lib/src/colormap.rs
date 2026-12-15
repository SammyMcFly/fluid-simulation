use bincode::{Decode, Encode};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub enum Colormap {
    #[default]
    Viridis,
    Magma,
    Inferno,
    Plasma,
    Turbo,
    Cividis,
    Blues,
}

impl Colormap {
    pub const LABELS: [&'static str; 7] = [
        "Viridis", "Magma", "Inferno", "Plasma", "Turbo", "Cividis", "Blues",
    ];

    pub const ALL: [Colormap; 7] = [
        Colormap::Viridis,
        Colormap::Magma,
        Colormap::Inferno,
        Colormap::Plasma,
        Colormap::Turbo,
        Colormap::Cividis,
        Colormap::Blues,
    ];

    pub fn gradient(self) -> colorous::Gradient {
        match self {
            Colormap::Viridis => colorous::VIRIDIS,
            Colormap::Magma => colorous::MAGMA,
            Colormap::Inferno => colorous::INFERNO,
            Colormap::Plasma => colorous::PLASMA,
            Colormap::Turbo => colorous::TURBO,
            Colormap::Cividis => colorous::CIVIDIS,
            Colormap::Blues => colorous::BLUES,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Colormap::Viridis => "Viridis",
            Colormap::Magma => "Magma",
            Colormap::Inferno => "Inferno",
            Colormap::Plasma => "Plasma",
            Colormap::Turbo => "Turbo",
            Colormap::Cividis => "Cividis",
            Colormap::Blues => "Blues",
        }
    }

    #[inline]
    pub fn eval(self, t: f32) -> [f32; 3] {
        let c = if self == Colormap::Blues {
            self.gradient()
                .eval_continuous((1. - t).clamp(0.0, 1.0) as f64)
        } else {
            self.gradient().eval_continuous(t.clamp(0.0, 1.0) as f64)
        };
        [c.r as f32 / 255.0, c.g as f32 / 255.0, c.b as f32 / 255.0]
    }
}

/// Normalizes a slice of values over `[min, max]` to [0, 1] and maps
/// through the colormap. `min` may be negative — signed quantities (e.g.
/// the signed distance to the closest boundary) then span the gradient
/// instead of collapsing into the bottom color. Values below `min` or
/// above `max` clamp to the respective end within [`Colormap::eval`].
pub fn values_to_colors(
    values: &[f32],
    min: f32,
    max: f32,
    cmap: Colormap,
    alpha: f32,
) -> Vec<[f32; 4]> {
    if values.is_empty() {
        return Vec::new();
    }
    let range = (max - min).max(1e-10);

    values
        .iter()
        .map(|&v| {
            let t = (v - min) / range;
            let [r, g, b] = cmap.eval(t);
            [r, g, b, alpha]
        })
        .collect()
}

/// Assign distinct colors based on integer IDs
pub fn ids_to_colors(ids: &[u32], max_id: u32, cmap: Colormap, alpha: f32) -> Vec<[f32; 4]> {
    ids.iter()
        .map(|&id| {
            let t = if max_id > 0 {
                id as f32 / max_id as f32
            } else {
                0.0
            };
            let [r, g, b] = cmap.eval(t);
            [r, g, b, alpha]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALPHA: f32 = 0.5;

    fn rgba(v: f32, min: f32, max: f32) -> [f32; 4] {
        values_to_colors(&[v], min, max, Colormap::Viridis, ALPHA)[0]
    }

    fn expected(t: f32) -> [f32; 4] {
        let [r, g, b] = Colormap::Viridis.eval(t);
        [r, g, b, ALPHA]
    }

    #[test]
    fn zero_min_keeps_legacy_positive_normalization() {
        // The historical min = 0 behavior must be reproducible exactly:
        // value 0 → bottom gradient color, value == max → top.
        assert_eq!(rgba(0.0, 0.0, 10.0), expected(0.0));
        assert_eq!(rgba(10.0, 0.0, 10.0), expected(1.0));
        assert_eq!(rgba(5.0, 0.0, 10.0), expected(0.5));
    }

    #[test]
    fn signed_range_spans_the_gradient() {
        // A negative min makes signed data readable: 0 sits mid-gradient
        // for the symmetric range [-10, 10], the min value at the bottom.
        assert_eq!(rgba(0.0, -10.0, 10.0), expected(0.5));
        assert_eq!(rgba(-10.0, -10.0, 10.0), expected(0.0));
        assert_eq!(rgba(-5.0, -10.0, 10.0), expected(0.25));
    }

    #[test]
    fn values_beyond_both_bounds_clamp_to_the_ends() {
        // Below min and above max (not just below 0 / above max).
        assert_eq!(rgba(-20.0, -10.0, 10.0), expected(0.0));
        assert_eq!(rgba(20.0, -10.0, 10.0), expected(1.0));
        // Fully negative range with values outside it.
        assert_eq!(rgba(-3.0, -2.0, -0.5), expected(0.0)); // below min
        assert_eq!(rgba(0.0, -2.0, -0.5), expected(1.0)); // above max
    }

    #[test]
    fn degenerate_min_max_range_does_not_panic() {
        // min == max hits the 1e-10 range guard: values at or below the
        // degenerate bound map to the bottom color...
        assert_eq!(rgba(5.0, 5.0, 5.0), expected(0.0));
        assert_eq!(rgba(4.0, 5.0, 5.0), expected(0.0));
        // ...and values above it to the top color.
        assert_eq!(rgba(6.0, 5.0, 5.0), expected(1.0));
    }

    #[test]
    fn empty_values_yield_no_colors() {
        assert!(values_to_colors(&[], 0.0, 1.0, Colormap::Viridis, ALPHA).is_empty());
    }

    #[test]
    fn nan_value_yields_definite_colors() {
        // NaN survives arithmetic into `eval`; the u8 conversion inside
        // colorous saturates the NaN components to 0 → black, unchanged
        // behavior from before this function knew about negative min.
        let [r, g, b, a] = rgba(f32::NAN, -10.0, 10.0);
        assert_eq!([r, g, b, a], [0.0, 0.0, 0.0, ALPHA]);
    }
}
