//! Optional single-mip refinement on two fixed bilinear sampling grids.
use crate::{decode_bc7, encoded_len, Error, Format, ImageView};

/// Refine BC7 alpha endpoints across block boundaries. Returns the number of
/// changed blocks. Call on one mip at a time, after encoding RGBA8 `image`
/// with [`crate::AlphaPolicy::PreserveAlphaTest`] at the same `threshold`.
///
/// Each changed block reduces the wrong bilinear cutoff decisions on at least
/// one of two grids without increasing them on either. Both include cells
/// shared with other blocks.
/// It preserves decoded RGB, zero source alpha and the decoded per-texel
/// decisions. Neither the peak nor the sum of squared alpha errors increases
/// in any block. Blocks that already violate the per-texel policy are skipped.
///
/// Each grid samples the centers of 4×4 or 8×8 equal subdivisions between
/// adjacent texel centers in both axes. It compares exact bilinear byte
/// values to `threshold - 0.5` (127.5 for a shader cutoff of 0.5).
/// Only complete cells inside the image count. Other UVs, wrapping, GPU
/// rounding and interpolation between mips can still give different results.
/// Threshold zero and images without a complete cell are left unchanged.
///
/// The pass is deterministic, visits blocks in row order, uses fixed stack
/// storage and does not change ordinary encoder output unless explicitly run.
/// Writes only the first [`encoded_len`] bytes. Returns [`Error::UnsupportedPolicy`]
/// for other channel layouts, [`Error::ShortOutput`] for insufficient block storage
/// or [`Error::Overflow`] for size overflow, before making any changes.
///
/// ```
/// use texture_compressor::{encode, refine_bc7_alpha_test, AlphaPolicy, Effort, Format, ImageView, Settings};
/// let rgba = [255; 4 * 8 * 8];
/// let mip = ImageView::rgba8(&rgba, 8, 8, 32)?;
/// let settings = Settings::new(Format::Bc7, Effort::Quality)
///     .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold: 128 });
/// let mut blocks = encode(mip, &settings)?;
/// let changed = refine_bc7_alpha_test(mip, 128, &mut blocks)?;
/// assert_eq!(changed, 0);
/// # Ok::<(), texture_compressor::Error>(())
/// ```
pub fn refine_bc7_alpha_test(
    image: ImageView<'_>,
    threshold: u8,
    blocks: &mut [u8],
) -> Result<usize, Error> {
    refine(image, threshold, blocks, false)
}

/// Refine the shape of the filtered alpha-test boundary, including cells
/// where both fixed sample grids already match.
///
/// Preserves the texel, RGB, peak-error and squared-error guarantees of
/// [`refine_bc7_alpha_test`]. Neither 4×4 nor 8×8 misclassification counts
/// can increase. Each change must also decrease an estimate of the area
/// where the source and decoded samples disagree. The estimate integrates
/// passing intervals along 16 horizontal and 16 vertical lines per cell.
/// This is an estimate, not a bound for arbitrary sampling positions.
/// Input requirements and errors are the same as [`refine_bc7_alpha_test`].
pub fn refine_bc7_alpha_contours(
    image: ImageView<'_>,
    threshold: u8,
    blocks: &mut [u8],
) -> Result<usize, Error> {
    refine(image, threshold, blocks, true)
}

fn refine(
    image: ImageView<'_>,
    threshold: u8,
    blocks: &mut [u8],
    contours: bool,
) -> Result<usize, Error> {
    if image.channels != 4 {
        return Err(Error::UnsupportedPolicy);
    }
    let len = encoded_len(Format::Bc7, image.width, image.height)?;
    let blocks = blocks
        .get_mut(..len)
        .ok_or(Error::ShortOutput)?
        .as_chunks_mut::<16>()
        .0;
    let (w, h) = (image.width as usize, image.height as usize);
    if threshold == 0 || w < 2 || h < 2 {
        return Ok(0);
    }
    let pitch = w.div_ceil(4);
    let mut changed = 0;
    for index in 0..blocks.len() {
        let block = blocks[index];
        let Some(fields) = Endpoints::alpha(block[0]) else {
            continue;
        };
        let (x0, y0) = (4 * (index % pitch), 4 * (index / pitch));
        let (nx, ny) = ((w - x0).min(4), (h - y0).min(4));
        let mut source = [0; 16];
        let original = decode_bc7(&block).map(|p| p[3]);
        for y in 0..ny {
            for x in 0..nx {
                source[y * 4 + x] = image.data[(y0 + y) * image.stride + 4 * (x0 + x) + 3];
            }
        }
        let target = Target {
            source,
            nx,
            ny,
            threshold,
        };
        let Some(limit) = target.error(&original) else {
            continue;
        };
        if limit.0 == 0 {
            continue;
        }
        let patch = Patch::load(image, blocks, index, threshold);
        let first = patch.misses(&original);
        if patch.count == 0 || (!contours && first == (0, 0)) {
            continue;
        }
        // The comparison is against the original block, including both
        // subsets in mode 7. Rank admissible changes by silhouette area
        // to avoid moving the edge just to fit a particular sample grid.
        let mut best = (patch.area(&original), first.0 * 4 + first.1, limit.0);
        let area_limit = best.0;
        if contours && area_limit == 0 {
            continue;
        }
        let mut winner = u128::from_le_bytes(block);
        // Keep p-bits, rotations and all RGB selectors fixed. Each trial updates
        // just one subset's endpoints in their original stored precision.
        for pair in 0..fields.pairs {
            let shift = fields.start + pair * 2 * fields.bits;
            let unit = 1u128 << fields.bits;
            let mask = unit - 1;
            let base = winner;
            let a = ((base >> shift) & mask) as i32;
            let b = ((base >> (shift + fields.bits)) & mask) as i32;
            let frozen = base & !((unit * unit - 1) << shift);
            let nearby = (-3_i32..=3)
                .flat_map(|x| (-3_i32..=3).map(move |y| (x, y)))
                .filter(|&p| p != (0, 0) && !STEPS.contains(&p));
            for (da, db) in STEPS.into_iter().chain(nearby) {
                let (lo, hi) = (a + da, b + db);
                if !(0..unit as i32).contains(&lo) || !(0..unit as i32).contains(&hi) {
                    continue;
                }
                let bits = frozen | ((lo as u128 + hi as u128 * unit) << shift);
                let mut consider = |bits: u128| {
                    let alpha = decode_bc7(&bits.to_le_bytes()).map(|p| p[3]);
                    let Some((sse, peak)) = target.error(&alpha) else {
                        return;
                    };
                    if sse > limit.0 || peak > limit.1 {
                        return;
                    }
                    let misses = patch.misses(&alpha);
                    if misses.0 <= first.0 && misses.1 <= first.1 && (contours || misses != first) {
                        let score = (patch.area(&alpha), misses.0 * 4 + misses.1, sse);
                        if score < best && (!contours || score.0 < area_limit) {
                            best = score;
                            winner = bits;
                        }
                    }
                };
                consider(bits);
                if let Some(other) = target.reselect(bits, fields.bits) {
                    consider(other);
                }
                if best.0 == 0 && best.1 == 0 {
                    break;
                }
            }
            if best.0 == 0 && best.1 == 0 {
                break;
            }
        }
        let result = winner.to_le_bytes();
        if result != block {
            blocks[index] = result;
            changed += 1;
        }
    }
    Ok(changed)
}

const STEPS: [(i32, i32); 16] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-4, 0),
    (4, 0),
    (0, -4),
    (0, 4),
];

struct Endpoints {
    start: usize,
    bits: usize,
    pairs: usize,
}

impl Endpoints {
    fn alpha(header: u8) -> Option<Self> {
        // Modes 4 and 5 can store alpha in a colour field via rotation.
        // Modes 6 and 7 put the shared low bits after all endpoint pairs.
        let mode = header.trailing_zeros();
        let (start, bits, pairs) = match mode {
            4 | 5 => {
                let rotation = usize::from((header >> (mode + 1)) & 3);
                let (color, scalar) = if mode == 4 { (5, 6) } else { (7, 8) };
                if rotation == 0 {
                    (8 + 6 * color, scalar, 1)
                } else {
                    (8 + 2 * (rotation - 1) * color, color, 1)
                }
            }
            6 => (7 + 6 * 7, 7, 1),
            7 => (8 + 6 + 12 * 5, 5, 2),
            _ => return None,
        };
        Some(Self { start, bits, pairs })
    }
}

struct Target {
    source: [u8; 16],
    nx: usize,
    ny: usize,
    threshold: u8,
}

impl Target {
    // Unrotated modes 4/5 have a dedicated alpha selector stream.
    // The first texel omits its high bit. Keep endpoint order fixed.
    fn reselect(&self, bits: u128, precision: usize) -> Option<u128> {
        let header = bits as u8;
        let (start, width) = match header {
            0x10 => (81, 3),
            0x90 => (50, 2),
            0x20 => (97, 2),
            _ => return None,
        };
        let offset = if precision == 8 { 50 } else { 38 };
        let endpoint = |shift: usize| {
            let code = (bits >> shift) as u16 & ((1 << precision) - 1);
            (code << (8 - precision)) | (code >> (2 * precision - 8))
        };
        let a = endpoint(offset);
        let b = endpoint(offset + precision);
        let palette =
            crate::decode::weights(width).map(|w| (((64 - w) * a + w * b + 32) >> 6) as u8);
        let mut candidate = bits;
        for y in 0..self.ny {
            for x in 0..self.nx {
                let i = 4 * y + x;
                let n = width - usize::from(i == 0);
                let shift = start + (i * width).saturating_sub(1);
                let mask = (1u128 << n) - 1;
                let src = self.source[i];
                let key = |v: u8| {
                    let invalid =
                        (src == 0 && v != 0) || (v >= self.threshold) != (src >= self.threshold);
                    (invalid, src.abs_diff(v))
                };
                let mut index = ((bits >> shift) & mask) as usize;
                for j in 0..1 << n {
                    if key(palette[j]) < key(palette[index]) {
                        index = j;
                    }
                }
                candidate = (candidate & !(mask << shift)) | ((index as u128) << shift);
            }
        }
        (candidate != bits).then_some(candidate)
    }

    fn error(&self, alpha: &[u8; 16]) -> Option<(u32, u8)> {
        let mut sse = 0;
        let mut peak = 0;
        for y in 0..self.ny {
            for x in 0..self.nx {
                let i = 4 * y + x;
                let (a, b) = (self.source[i], alpha[i]);
                if (a == 0 && b != 0) || (a >= self.threshold) != (b >= self.threshold) {
                    return None;
                }
                let e = a.abs_diff(b);
                sse += u32::from(e).pow(2);
                peak = peak.max(e);
            }
        }
        Some((sse, peak))
    }
}

// One texel of context around a 4x4 block gives at most 5x5 complete
// cells. Only the center changes. Border values include any improvements
// already accepted to the left and above in the same pass.
struct Patch {
    source: [u8; 36],
    decoded: [u8; 36],
    cells: [(usize, u64, u64); 25],
    count: usize,
    threshold: u8,
}

impl Patch {
    fn load(image: ImageView<'_>, blocks: &[[u8; 16]], index: usize, threshold: u8) -> Self {
        let (w, h) = (image.width as usize, image.height as usize);
        let pitch = w.div_ceil(4);
        let (x0, y0) = (index % pitch * 4, index / pitch * 4);
        let (left, top) = (x0.saturating_sub(1), y0.saturating_sub(1));
        let (right, bottom) = (x0.saturating_add(5).min(w), y0.saturating_add(5).min(h));
        let mut source = [0; 36];
        let mut patch = Self {
            source: [0; 36],
            decoded: [0; 36],
            cells: [(0, 0, 0); 25],
            count: 0,
            threshold,
        };
        let at = |x: usize, y: usize| (1 + y - y0) * 6 + (1 + x - x0);
        for by in top / 4..=(bottom - 1) / 4 {
            for bx in left / 4..=(right - 1) / 4 {
                let texels = decode_bc7(&blocks[by * pitch + bx]);
                for y in top.max(by * 4)..bottom.min(by * 4 + 4) {
                    for x in left.max(bx * 4)..right.min(bx * 4 + 4) {
                        let j = at(x, y);
                        source[j] = image.data[y * image.stride + x * 4 + 3];
                        patch.decoded[j] = texels[y % 4 * 4 + x % 4][3];
                    }
                }
            }
        }
        for y in top..bottom - 1 {
            for x in left..right - 1 {
                let j = at(x, y);
                let values = [j, j + 1, j + 6, j + 7];
                // A convex combination cannot cross the cutoff when
                // all decoded corners are on the same side. Their side
                // is invariant even for an unmodified neighbouring block.
                let side = patch.decoded[j] >= threshold;
                if values
                    .iter()
                    .all(|&i| (patch.decoded[i] >= threshold) == side)
                {
                    continue;
                }
                patch.cells[patch.count] = (
                    j,
                    mask::<4>(&source, j, threshold),
                    mask::<8>(&source, j, threshold),
                );
                patch.count += 1;
            }
        }
        patch.source = source;
        patch
    }
    fn area(&self, alpha: &[u8; 16]) -> u32 {
        let mut decoded = self.decoded;
        for y in 0..4 {
            let j = 7 + y * 6;
            decoded[j..j + 4].copy_from_slice(&alpha[4 * y..4 * y + 4]);
        }
        let mut sum = 0;
        for &(j, _, _) in &self.cells[..self.count] {
            let sides = |p: &[u8; 36]| {
                [j, j + 1, j + 6, j + 7]
                    .map(|i| 2 * (i32::from(p[i]) - i32::from(self.threshold)) + 1)
            };
            let src = sides(&self.source);
            let dst = sides(&decoded);
            if src == dst {
                continue;
            }
            for y in (1..32).step_by(2) {
                for (u, v) in [(1, 2), (2, 1)] {
                    let span = |p: [i32; 4]| {
                        let a = p[0] * (32 - y) + p[v] * y;
                        let b = p[u] * (32 - y) + p[3] * y;
                        interval(a, b)
                    };
                    let (lo, hi) = span(src);
                    let (left, right) = span(dst);
                    sum +=
                        (hi - lo) + (right - left) - 2 * hi.min(right).saturating_sub(lo.max(left));
                }
            }
        }
        sum
    }

    fn misses(&self, alpha: &[u8; 16]) -> (u32, u32) {
        let mut decoded = self.decoded;
        for y in 0..4 {
            let j = 7 + y * 6;
            decoded[j..j + 4].copy_from_slice(&alpha[4 * y..4 * y + 4]);
        }
        let mut errors = (0, 0);
        for &(j, coarse, fine) in &self.cells[..self.count] {
            errors.0 += (coarse ^ mask::<4>(&decoded, j, self.threshold)).count_ones();
            errors.1 += (fine ^ mask::<8>(&decoded, j, self.threshold)).count_ones();
        }
        errors
    }
}

// The passing portion of a bilinear cell on a horizontal or vertical
// line is an interval. Keep its boundary in 16-bit fixed point. Inputs
// are signed distances to the cutoff scaled by 64 (absolute value <= 16288).
fn interval(a: i32, b: i32) -> (u32, u32) {
    const ONE: u32 = 65536;
    match (a >= 0, b >= 0) {
        (true, true) => (0, ONE),
        (false, false) => (0, 0),
        (left, _) => {
            let x = (a.unsigned_abs() * ONE + (a - b).unsigned_abs() / 2) / (a - b).unsigned_abs();
            if left {
                (0, x)
            } else {
                (x, ONE)
            }
        }
    }
}

// Grid coordinates are odd multiples of 1/(2*N). With N <= 8 a
// complete cell fits in a u64 and every weighted sum fits in i32.
fn mask<const N: i32>(p: &[u8; 36], i: usize, t: u8) -> u64 {
    let [a, b, c, d] = [i, i + 1, i + 6, i + 7].map(|j| i32::from(p[j]));
    let scale = 2 * N;
    let cutoff = (2 * i32::from(t) - 1) * 2 * N * N;
    let mut mask = 0;
    for y in 0..N {
        let left = a * scale + (c - a) * (2 * y + 1);
        let right = b * scale + (d - b) * (2 * y + 1);
        for x in 0..N {
            mask = (mask << 1) | u64::from(left * scale + (right - left) * (2 * x + 1) >= cutoff);
        }
    }
    mask
}
