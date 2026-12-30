//! Compare decoded texels and encoding time on small, generated UI textures.
//! Run with `cargo run --release --example bc7_cutout`.
use std::{hint::black_box, time::Instant};
use texture_compressor::{encode, encode_into, AlphaPolicy, Effort, Format, ImageView, Settings};

const SIDE: usize = 64;

// The colour ramp continues under transparent texels. The diagonal edge
// crosses multiple blocks and has either hard or antialiased coverage.
fn image(kind: &str) -> Vec<u8> {
    (0..SIDE * SIDE)
        .flat_map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let edge = (x + 3 * y) % 17;
            let alpha = match kind {
                "opaque" => 255,
                "hard" => {
                    if edge < 8 {
                        0
                    } else {
                        255
                    }
                }
                _ => [
                    0, 0, 0, 0, 1, 4, 17, 47, 91, 150, 201, 237, 254, 255, 255, 255, 255,
                ][edge],
            };
            [(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8, alpha]
        })
        .collect()
}

const THRESHOLD: u8 = 128;

fn report(rgba: &[u8], blocks: &[u8], policy: AlphaPolicy) {
    let mut flips = 0;
    let mut peak = [0u8; 2];
    let mut squared = [0u64; 2];
    let (mut zeros, mut changed) = (0, 0);
    for (index, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let mut decoded = [0; 64];
        bcdec_rs::bc7(block, &mut decoded, 16);
        for (i, dst) in decoded.as_chunks::<4>().0.iter().enumerate() {
            let x = index % (SIDE / 4) * 4 + i % 4;
            let y = index / (SIDE / 4) * 4 + i / 4;
            let off = (y * SIDE + x) * 4;
            let src = &rgba[off..off + 4];
            flips += usize::from((src[3] >= THRESHOLD) != (dst[3] >= THRESHOLD));
            if src[3] == 0 {
                zeros += 1;
                changed += usize::from(dst[3] != 0);
            }
            for c in 0..4 {
                let group = usize::from(c == 3);
                let error = src[c].abs_diff(dst[c]);
                peak[group] = peak[group].max(error);
                squared[group] += u64::from(error).pow(2);
            }
        }
    }
    let pixels = (SIDE * SIDE) as f64;
    let rgb = (squared[0] as f64 / (3.0 * pixels)).sqrt();
    let alpha = (squared[1] as f64 / pixels).sqrt();
    println!(
        "changed zero {changed}/{zeros}  cutoff flips {flips}  peak RGB/A {}/{}  RMSE RGB/A {rgb:.2}/{alpha:.2}",
        peak[0], peak[1]
    );
    if matches!(policy, AlphaPolicy::PreserveAlphaTest { .. }) {
        assert_eq!(flips, 0);
    }
    if policy != AlphaPolicy::Opaque {
        assert_eq!(changed, 0);
    }
}

fn main() {
    for kind in ["opaque", "hard", "soft"] {
        let rgba = image(kind);
        let view = ImageView::rgba8(&rgba, SIDE as u32, SIDE as u32, SIDE * 4).unwrap();
        for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
            let ordinary = Settings::new(Format::Bc7, effort);
            let baseline = encode(view, &ordinary).unwrap();
            for settings in [
                ordinary,
                ordinary.with_alpha(AlphaPolicy::PreserveZeroAlpha),
                ordinary.with_alpha(AlphaPolicy::PreserveAlphaTest {
                    threshold: THRESHOLD,
                }),
            ] {
                let mut blocks = encode(view, &settings).unwrap();
                // Median of five serial encodes, excluding allocation and decoding.
                let mut samples = [0.; 5];
                for seconds in &mut samples {
                    let start = Instant::now();
                    encode_into(view, &settings, black_box(&mut blocks)).unwrap();
                    *seconds = start.elapsed().as_secs_f64();
                }
                samples.sort_by(f64::total_cmp);
                let rate = (SIDE * SIDE) as f64 / samples[2] / 1e6;
                if kind == "opaque" {
                    assert_eq!(blocks, baseline);
                }
                print!("{kind} {effort:?} {:?}  {rate:.3} MP/s  ", settings.alpha);
                report(&rgba, &blocks, settings.alpha);
            }
        }
    }
}
