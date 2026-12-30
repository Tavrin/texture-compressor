//! BC7 Quality refinement for an inclusive alpha test.
//!
//! Keep decoded RGB fixed. A crossing can move even when both texels
//! decode on the correct side, so include the error at the source crossing
//! on each horizontal and vertical edge inside this independent block.
use super::*;

#[derive(Clone, Copy, Default)]
struct Crossing {
    i: u8,
    j: u8,
    weight: i32,
}

struct Edges {
    crossings: [Crossing; 24],
    count: usize,
}

impl Edges {
    fn new(src: &[u8; 16], threshold: u8) -> Self {
        let mut edges = Self {
            crossings: [Crossing::default(); 24],
            count: 0,
        };
        for i in 0..16 {
            for step in [1, 4] {
                let j = i + step;
                if j >= 16
                    || (step == 1 && i % 4 == 3)
                    || (src[i] >= threshold) == (src[j] >= threshold)
                {
                    continue;
                }
                // The boundary between failing byte t-1 and passing byte t
                // is t-1/2. The fraction along i -> j lies in (0,1).
                let span = i32::from(src[i].abs_diff(src[j]));
                let distance = (2 * i32::from(src[i]) - 2 * i32::from(threshold) + 1).abs();
                edges.crossings[edges.count] = Crossing {
                    i: i as u8,
                    j: j as u8,
                    weight: (distance * 16 + span / 2) / span,
                };
                edges.count += 1;
            }
        }
        edges
    }

    fn score(&self, error: &[i32; 16], sse: u32) -> u64 {
        // Integer weights sum to 32. One crossing carries the weight of
        // one texel. A 4x4 block has at most 24 such contributions.
        let mut score = u64::from(sse) * 1024;
        for &Crossing { i, j, weight } in &self.crossings[..self.count] {
            let e = (32 - weight) * error[usize::from(i)] + weight * error[usize::from(j)];
            score += (e * e) as u64;
        }
        score
    }
}

pub(super) fn polish(
    px: &Block,
    threshold: u8,
    fit: &mut Fit,
    channel: usize,
    precision: Prec,
    levels: &Levels,
) {
    let src = px.map(|p| p[3]);
    if src.iter().all(|&a| a < threshold) || src.iter().all(|&a| a >= threshold) {
        return;
    }
    let weights = fit.idx.map(|i| levels.w[usize::from(i)]);
    let mut ep = fit.d.map(|p| p[channel]);
    let evaluate = |ep: [i32; 2], limit: u32| {
        let mut error = [0; 16];
        let mut sse = 0;
        for i in 0..16 {
            let alpha = ep[0] + ((weights[i] * (ep[1] - ep[0]) + 32) >> 6);
            if !alpha_matches(src[i], alpha as u8, threshold) {
                return None;
            }
            error[i] = alpha - i32::from(src[i]);
            sse += (error[i] * error[i]) as u32;
            if sse > limit {
                return None;
            }
        }
        Some((error, sse))
    };
    let Some((error, limit)) = evaluate(ep, u32::MAX) else {
        return;
    };
    if limit == 0 {
        return;
    }
    let edges = Edges::new(&src, threshold);
    let mut best = edges.score(&error, limit);
    ep = refine_endpoints(ep, precision, |trial| {
        let Some((error, sse)) = evaluate(trial, limit) else {
            return false;
        };
        let score = edges.score(&error, sse);
        if score >= best {
            return false;
        }
        best = score;
        true
    });

    // Try the same endpoint search with free choices among selectors that
    // give exactly the same decoded RGB. Start at the fixed-selector winner.
    if best != 0 {
        let allowed = selector_masks(fit, channel, precision, levels);
        if allowed.iter().any(|mask| !mask.is_power_of_two()) {
            let mut improves = |trial| {
                let Some((idx, error, sse)) =
                    reassign(&src, threshold, trial, levels, &allowed, limit)
                else {
                    return false;
                };
                let score = edges.score(&error, sse);
                if score >= best {
                    return false;
                }
                best = score;
                fit.idx = idx;
                true
            };
            improves(ep);
            ep = refine_endpoints(ep, precision, improves);
        }
    }
    for (p, value) in fit.d.iter_mut().zip(ep) {
        p[channel] = value;
    }
}

fn refine_endpoints(
    mut ep: [i32; 2],
    precision: Prec,
    mut improves: impl FnMut([i32; 2]) -> bool,
) -> [i32; 2] {
    // Work in stored code units. Mode 6 shares each endpoint's p-bit
    // with RGB, so only even changes to its eight-bit code are legal.
    let stride = if precision.pbit == PBit::None { 1 } else { 2 };
    let bits = precision.bits as u32;
    for radius in [8, 4, 2, 1] {
        for end in 0..2 {
            let code = ep[end] >> (8 - bits);
            for step in [-radius, radius] {
                let next = code + stride * step;
                if !(0..1 << bits).contains(&next) {
                    continue;
                }
                let mut trial = ep;
                trial[end] = expand(next as u32, bits) as i32;
                if improves(trial) {
                    ep = trial;
                }
            }
        }
    }
    ep
}

// Entries sharing all decoded colour channels form contiguous runs.
// The alpha stream of unrotated modes 4 and 5 has no shared channels.
fn selector_masks(fit: &Fit, channel: usize, precision: Prec, levels: &Levels) -> [u16; 16] {
    if channel == 3 && precision.pbit == PBit::None {
        return [u16::MAX; 16];
    }
    let mut runs = [0u16; 16];
    let mut start = 0;
    let mut last = [0; 3];
    for (j, &w) in levels.w.iter().enumerate() {
        let rgb = core::array::from_fn(|c| {
            if c == channel {
                0
            } else {
                ((64 - w) * fit.d[0][c] + w * fit.d[1][c] + 32) >> 6
            }
        });
        if j != 0 && rgb != last {
            runs[start..j].fill(((1u32 << j) - (1u32 << start)) as u16);
            start = j;
        }
        last = rgb;
    }
    let n = levels.w.len();
    runs[start..n].fill(((1u32 << n) - (1u32 << start)) as u16);
    fit.idx.map(|i| runs[usize::from(i)])
}

fn reassign(
    src: &[u8; 16],
    threshold: u8,
    ep: [i32; 2],
    levels: &Levels,
    allowed: &[u16; 16],
    limit: u32,
) -> Option<([u8; 16], [i32; 16], u32)> {
    let mut palette = [0u8; 16];
    let mut legal = [0u16; 3];
    for (j, &w) in levels.w.iter().enumerate() {
        let a = (ep[0] + ((w * (ep[1] - ep[0]) + 32) >> 6)) as u8;
        palette[j] = a;
        if a == 0 {
            legal[0] |= 1 << j;
        }
        legal[1 + usize::from(a >= threshold)] |= 1 << j;
    }
    let mut idx = [0u8; 16];
    let mut error = [0; 16];
    let mut sse = 0;
    for i in 0..16 {
        let a = src[i];
        let class = if a == 0 {
            0
        } else {
            1 + usize::from(a >= threshold)
        };
        let mut mask = allowed[i] & legal[class];
        if mask == 0 {
            return None;
        }
        let mut j = mask.trailing_zeros() as usize;
        let mut best = palette[j].abs_diff(a);
        mask &= mask - 1;
        // Palette alpha is monotonic in selector order. Stop after the
        // first increase in error and keep the lower selector on ties.
        while mask != 0 && best != 0 {
            let next = mask.trailing_zeros() as usize;
            let e = palette[next].abs_diff(a);
            if e > best {
                break;
            }
            if e < best {
                j = next;
                best = e;
            }
            mask &= mask - 1;
        }
        idx[i] = j as u8;
        error[i] = i32::from(palette[j]) - i32::from(a);
        sse += u32::from(best).pow(2);
        if sse > limit {
            return None;
        }
    }
    Some((idx, error, sse))
}

#[cfg(test)]
mod tests {
    use super::search::Cand;
    use super::*;

    fn decode(bytes: [u8; 16]) -> Block {
        let mut texels = [0; 64];
        bcdec_rs::bc7(&bytes, &mut texels, 16);
        *texels.as_chunks::<4>().0.first_chunk::<16>().unwrap()
    }

    #[test]
    fn polish_preserves_colour_and_both_sides_of_edges() {
        let fit = |last: u8, low: [i32; 4], high: [i32; 4]| Fit {
            d: [low, high],
            idx: core::array::from_fn(|i| if i % 2 == 0 { last } else { 0 }),
            err: 0,
        };
        let low = [0; 4];
        let high = [255; 4];
        for candidate in [
            Cand::Six(fit(15, low, [15, 111, 235, 235])),
            Cand::Dual {
                mode: 5,
                rotation: 0,
                sel: 0,
                color: fit(3, low, high),
                alpha: fit(3, low, [0, 0, 0, 242]),
            },
            Cand::Dual {
                mode: 4,
                rotation: 0,
                sel: 0,
                color: fit(3, low, high),
                alpha: fit(7, low, [0, 0, 0, 243]),
            },
            Cand::Dual {
                mode: 5,
                rotation: 1,
                sel: 0,
                color: fit(3, low, [243, 255, 255, 0]),
                alpha: fit(3, low, high),
            },
        ] {
            let px = core::array::from_fn(|i| [0, 0, 0, if i % 2 == 0 { 255 } else { 0 }]);
            let baseline = decode(candidate.pack_cutout(&px, 128, false));
            let result = decode(candidate.pack_cutout(&px, 128, true));
            assert!(baseline[0][3] < 255);
            // Sample just inside the source silhouette, between a zero
            // texel and a fully covered one. Both fits preserve the texel
            // decisions, but only the refined one passes at this point.
            let passes = |block: &Block| {
                51 * u32::from(block[0][3]) + 49 * u32::from(block[1][3]) >= 100 * 128
            };
            assert!(!passes(&baseline));
            assert!(passes(&result));
            for i in 0..16 {
                assert_eq!(&baseline[i][..3], &result[i][..3]);
                assert_eq!(result[i][3], px[i][3]);
            }
        }
    }

    #[test]
    fn equal_colour_selectors_can_recover_distinct_alpha_values() {
        // With identical selectors, the two middle texels cannot reproduce
        // their source alphas. Each has a neighbour in the palette with
        // the same RGB and a closer alpha.
        let candidate = Cand::Six(Fit {
            d: [[0; 4], [1, 1, 1, 255]],
            idx: core::array::from_fn(|i| [0, 0, 15, 15][i % 4]),
            err: 0,
        });
        let px = core::array::from_fn(|i| [0, 0, 0, [0, 16, 239, 255][i % 4]]);
        let before = decode(candidate.pack_cutout(&px, 128, false));
        let after = decode(candidate.pack_cutout(&px, 128, true));
        assert_eq!(before[0], before[1]);
        assert_eq!(before[2], before[3]);
        assert!(after[0][3] < after[1][3]);
        assert!(after[2][3] < after[3][3]);
        for i in 0..16 {
            assert_eq!(&after[i][..3], &before[i][..3]);
            assert!(alpha_matches(px[i][3], after[i][3], 128));
            assert!(px[i][3].abs_diff(after[i][3]) <= px[i][3].abs_diff(before[i][3]));
        }
    }

    #[test]
    fn crossing_error_prefers_aligned_edges_with_equal_texel_sse() {
        let source = core::array::from_fn(|i| if i % 2 == 0 { 0 } else { 255 });
        let edges = Edges::new(&source, 128);
        assert_eq!(edges.count, 12);
        let centred = core::array::from_fn(|i| if i % 2 == 0 { -1 } else { 1 });
        assert!(edges.score(&centred, 16) < edges.score(&[1; 16], 16));
    }
}
