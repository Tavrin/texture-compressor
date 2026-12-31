//! Shared fixtures, box filter and independent decoder for the cutout examples.
use texture_compressor::AlphaPolicy;

pub const CUTOFF: u8 = 128;

fn inside(kind: &str, x: f64, y: f64) -> bool {
    if kind == "fern" {
        // Leaflets on either side of a curved central stem.
        let dx = (x - 44.0 - 0.003 * y * y).abs();
        let length = 6.0 + 0.48 * y;
        let dy = (y + 0.52 * dx) % 11.0 - 5.5;
        dx < 0.9 || (2.0 * dx / length - 1.0).powi(2) + (dy / 3.2).powi(2) < 1.0
    } else {
        // Sparse blades, narrower toward their tips.
        (0..11).any(|i| {
            let t = (65.0 - y) / (33.0 + f64::from(i * 19 % 32));
            let bend = f64::from(i * 13 % 25) - 12.0;
            let center = 4.0 + f64::from(i * 9) + bend * t * t;
            (x - center).abs() < 0.95 * (1.0 - t)
        })
    }
}

pub fn base(kind: &str, width: usize, height: usize) -> Vec<u8> {
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let mut covered = 0;
            for dy in 0..4 {
                for dx in 0..4 {
                    if inside(
                        kind,
                        x as f64 + (dx as f64 + 0.5) / 4.0,
                        y as f64 + (dy as f64 + 0.5) / 4.0,
                    ) {
                        covered += 1;
                    }
                }
            }
            pixels.extend_from_slice(&[
                (30 + x / 2) as u8,
                (189 - y + x / 3) as u8,
                (25 + (x * 5 + y * 7) % 31) as u8,
                ((covered * 255 + 8) / 16) as u8,
            ]);
        }
    }
    pixels
}

// Each box covers whole base texels. Adjacent boxes differ by at most
// one texel per axis, and the final row and column always contribute.
pub fn box_filter(base: &[u8], (width, height): (usize, usize), w: usize, h: usize) -> Vec<u8> {
    // Both dimensions originate in u32 image views. A valid long thin
    // image can still overflow a 32-bit product before division.
    let scale = |i: usize, n: usize, d: usize| (i as u64 * n as u64 / d as u64) as usize;
    let mut mip = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u64; 4];
            let mut count = 0;
            for sy in scale(y, height, h)..scale(y + 1, height, h) {
                for sx in scale(x, width, w)..scale(x + 1, width, w) {
                    for (c, s) in sum.iter_mut().enumerate() {
                        *s += u64::from(base[(sy * width + sx) * 4 + c]);
                    }
                    count += 1;
                }
            }
            mip.extend_from_slice(&sum.map(|s| ((s + count / 2) / count) as u8));
        }
    }
    mip
}

// Count decoded passes and individual decision changes, excluding block padding.
pub fn decoded_counts(
    blocks: &[u8],
    data: &[u8],
    w: usize,
    h: usize,
    policy: AlphaPolicy,
) -> (usize, usize) {
    assert_eq!(blocks.len(), w.div_ceil(4) * h.div_ceil(4) * 16);
    let mut passed = 0;
    let mut changes = 0;
    for (index, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let mut decoded = [0; 64];
        bcdec_rs::bc7(block, &mut decoded, 16);
        for (i, p) in decoded.as_chunks::<4>().0.iter().enumerate() {
            let x = index % w.div_ceil(4) * 4 + i % 4;
            let y = index / w.div_ceil(4) * 4 + i / 4;
            if x < w && y < h {
                let a = data[(y * w + x) * 4 + 3];
                passed += usize::from(p[3] >= CUTOFF);
                changes += usize::from((a >= CUTOFF) != (p[3] >= CUTOFF));
                if a == 0 && policy != AlphaPolicy::Opaque {
                    assert_eq!(p[3], 0);
                }
            }
        }
    }
    (passed, changes)
}
