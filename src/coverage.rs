//! Coverage measured at one byte threshold in a caller-supplied mip chain.
use crate::{AlphaPolicy, Error, ImageView};

/// Fraction of the base image passing an inclusive alpha test.
///
/// Measure once with [`Self::from_base`]. Apply [`Self::adjust_mip`] separately
/// to each smaller, independently filtered RGBA8 level, then encode all
/// levels including the base with [`Self::policy`]. This does not generate
/// mipmaps, filter colour or change any encoder defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlphaCoverage {
    threshold: u8,
    passing: usize,
    total: usize,
}

impl AlphaCoverage {
    /// Count visible texels with `alpha >= threshold`, ignoring row padding.
    /// Threshold zero passes every texel. Returns [`Error::UnsupportedPolicy`]
    /// for views other than RGBA8.
    pub fn from_base(image: ImageView<'_>, threshold: u8) -> Result<Self, Error> {
        if image.channels != 4 {
            return Err(Error::UnsupportedPolicy);
        }
        let width = image.width as usize;
        let height = image.height as usize;
        let total = width * height;
        let passing = if threshold == 0 {
            total
        } else {
            image
                .data
                .chunks(image.stride)
                .take(height)
                .map(|row| {
                    row[..4 * width]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .filter(|p| p[3] >= threshold)
                        .count()
                })
                .sum()
        };
        Ok(Self {
            threshold,
            passing,
            total,
        })
    }

    /// The BC7 policy that keeps this cutoff and exact zero alpha after decoding.
    pub fn policy(self) -> AlphaPolicy {
        AlphaPolicy::PreserveAlphaTest {
            threshold: self.threshold,
        }
    }

    /// Adjust a straight-alpha RGBA8 mip in place and return its passing count.
    ///
    /// The target is the base fraction times the visible mip texel count,
    /// rounded to the nearest integer (ties up). For positive thresholds it
    /// is capped at the number of nonzero alphas. Fully transparent texels
    /// never become visible. Tiny silhouettes can therefore disappear.
    ///
    /// Keep the largest alphas, spreading ties evenly in row-major order.
    /// Only texels that must change sides move, to `threshold` or
    /// `threshold - 1`. RGB and row padding are untouched. For threshold zero
    /// this is a no-op. Use unadjusted input to generate the next level.
    ///
    /// Uses a fixed 256-entry histogram and no allocation. Validation errors
    /// match [`ImageView::rgba8`] and leave the input unchanged.
    pub fn adjust_mip(
        self,
        rgba: &mut [u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<usize, Error> {
        ImageView::rgba8(rgba, width, height, stride)?;
        let (width, height) = (width as usize, height as usize);
        let total = width * height;
        if self.threshold == 0 {
            return Ok(total);
        }

        let mut hist = [0usize; 256];
        for row in rgba.chunks(stride).take(height) {
            for p in row[..4 * width].as_chunks::<4>().0 {
                hist[usize::from(p[3])] += 1;
            }
        }
        // Both sample counts fit in usize for validated RGBA8 views, but
        // their product can exceed u64 on a 64-bit target.
        let target = ((self.passing as u128 * total as u128 + self.total as u128 / 2)
            / self.total as u128) as usize;
        let target = target.min(total - hist[0]);
        let current: usize = hist[usize::from(self.threshold)..].iter().sum();
        if current == target {
            return Ok(target);
        }

        // All alphas above the pivot pass. Distribute the remaining slots
        // across the pivot's occurrences instead of filling the top rows.
        let mut pivot = u8::MAX;
        let mut keep = target;
        while keep > hist[usize::from(pivot)] {
            keep -= hist[usize::from(pivot)];
            pivot -= 1;
        }
        let ties = hist[usize::from(pivot)];
        let mut phase = ties / 2;
        for row in rgba.chunks_mut(stride).take(height) {
            for p in row[..4 * width].as_chunks_mut::<4>().0 {
                let pass = if p[3] == pivot {
                    phase += keep;
                    if phase >= ties {
                        phase -= ties;
                        true
                    } else {
                        false
                    }
                } else {
                    p[3] > pivot
                };
                if pass != (p[3] >= self.threshold) {
                    p[3] = if pass {
                        self.threshold
                    } else {
                        self.threshold - 1
                    };
                }
            }
        }
        Ok(target)
    }
}
