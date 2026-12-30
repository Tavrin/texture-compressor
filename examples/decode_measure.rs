//! Decode speed on one thread against `bcdec_rs`, on a generated 2048x2048 picture.
//!
//! `cargo run --release --example decode_measure`
use std::hint::black_box;
use std::time::Instant;
use texture_compressor::*;

const SIZE: usize = 2048;
const RUNS: usize = 9;

/// Smooth shapes, hard edges and grain. Alpha has flat and soft areas.
fn picture() -> Vec<u8> {
    let mut state = 1u32;
    let mut out = Vec::with_capacity(SIZE * SIZE * 4);
    for y in 0..SIZE {
        for x in 0..SIZE {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let grain = (state >> 28) as f32;
            let (u, v) = (x as f32 / 97.0, y as f32 / 61.0);
            let wave = (u.sin() + v.cos()) * 50.0 + 110.0;
            let tile = if (x / 37 + y / 53) % 3 == 0 {
                40.0
            } else {
                0.0
            };
            let alpha = ((u * 0.3).sin() * (v * 0.4).sin() + 0.5) * 400.0;
            for value in [
                wave + tile + grain,
                wave * 0.7 + grain,
                200.0 - wave + tile,
                alpha,
            ] {
                out.push(value.clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}
fn median(mut seconds: Vec<f64>) -> f64 {
    seconds.sort_by(f64::total_cmp);
    (SIZE * SIZE) as f64 / 1e6 / seconds[seconds.len() / 2]
}
fn compare<T: Clone + Default + PartialEq>(
    name: &str,
    format: DecodeFormat,
    blocks: &[u8],
    ours: impl Fn(&[u8], &mut [T], usize),
    theirs: impl Fn(&[u8], &mut [T], usize),
) {
    let c = format.channels();
    let pitch = SIZE * c;
    let mut a = vec![T::default(); pitch * SIZE];
    let mut b = a.clone();
    let (mut mine, mut other) = (Vec::new(), Vec::new());
    // The first round only warms up.
    for round in 0..=RUNS {
        let start = Instant::now();
        ours(black_box(blocks), black_box(&mut a), pitch);
        let first = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for (i, block) in black_box(blocks)
            .chunks_exact(format.block_size())
            .enumerate()
        {
            let at = i / (SIZE / 4) * 4 * pitch + i % (SIZE / 4) * 4 * c;
            theirs(block, &mut black_box(&mut b)[at..], pitch);
        }
        let second = start.elapsed().as_secs_f64();
        if round > 0 {
            mine.push(first);
            other.push(second);
        }
    }
    let (mine, other) = (median(mine), median(other));
    let equal = if a == b { "equal" } else { "different" };
    println!(
        "{name:<22} {mine:8.0} {other:8.0} {:6.2}x  {equal}",
        mine / other
    );
}
fn bytes(
    name: &str,
    format: DecodeFormat,
    blocks: &[u8],
    theirs: impl Fn(&[u8], &mut [u8], usize),
) {
    let ours = |blocks: &[u8], out: &mut [u8], stride: usize| {
        decode_into(blocks, format, SIZE as u32, SIZE as u32, out, stride).expect("valid image");
    };
    compare(name, format, blocks, ours, theirs);
}
fn halves(name: &str, format: DecodeFormat, blocks: &[u8]) {
    let ours = |blocks: &[u8], out: &mut [u16], stride: usize| {
        decode_hdr_into(blocks, format, SIZE as u32, SIZE as u32, out, stride)
            .expect("valid image");
    };
    let signed = format == DecodeFormat::Bc6hSf16;
    compare(name, format, blocks, ours, |b, out: &mut [u16], pitch| {
        bcdec_rs::bc6h_half(b, out, pitch, signed)
    });
}
fn main() -> Result<(), Error> {
    let size = SIZE as u32;
    let rgba = picture();
    let image = ImageView::rgba8(&rgba, size, size, SIZE * 4)?;
    let make = |format, effort| encode(image, &Settings::new(format, effort));
    println!(
        "{:<22} {:>8} {:>8}   ratio  output",
        "megapixels/s", "ours", "bcdec_rs"
    );

    let bc1 = make(Format::Bc1, Effort::Fast)?;
    bytes("BC1", DecodeFormat::Bc1, &bc1, bcdec_rs::bc1);
    let bc3 = make(Format::Bc3, Effort::Fast)?;
    // Any eight bytes are valid BC2 alpha, so BC3 blocks serve for BC2 too.
    bytes("BC2", DecodeFormat::Bc2, &bc3, bcdec_rs::bc2);
    bytes("BC3", DecodeFormat::Bc3, &bc3, bcdec_rs::bc3);
    let bc4 = make(Format::Bc4, Effort::Fast)?;
    bytes("BC4", DecodeFormat::Bc4, &bc4, |b, o, p| {
        bcdec_rs::bc4(b, o, p, false)
    });
    // The same bits read as signed values.
    bytes("BC4 signed", DecodeFormat::Bc4Snorm, &bc4, |b, o, p| {
        bcdec_rs::bc4(b, o, p, true)
    });
    let bc5 = make(Format::Bc5, Effort::Fast)?;
    bytes("BC5", DecodeFormat::Bc5, &bc5, |b, o, p| {
        bcdec_rs::bc5(b, o, p, false)
    });
    bytes("BC5 signed", DecodeFormat::Bc5Snorm, &bc5, |b, o, p| {
        bcdec_rs::bc5(b, o, p, true)
    });
    let bc7 = make(Format::Bc7, Effort::Balanced)?;
    bytes("BC7 with alpha", DecodeFormat::Bc7, &bc7, bcdec_rs::bc7);
    let mut opaque = rgba.clone();
    opaque
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|p| p[3] = 255);
    let opaque = ImageView::rgba8(&opaque, size, size, SIZE * 4)?;
    let bc7 = encode(opaque, &Settings::new(Format::Bc7, Effort::Balanced))?;
    bytes("BC7 opaque", DecodeFormat::Bc7, &bc7, bcdec_rs::bc7);

    let rgb: Vec<f32> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]].map(|v| (f32::from(v) - 60.0) / 32.0))
        .collect();
    let image = HdrImageView::rgb_f32(&rgb, size, size, SIZE * 3)?;
    for (name, format) in [
        ("BC6H unsigned", Format::Bc6hUf16),
        ("BC6H signed", Format::Bc6hSf16),
    ] {
        let blocks = encode_hdr(image, &Settings::new(format, Effort::Fast))?;
        halves(name, format.into(), &blocks);
    }

    // Mixed modes from one block to the next, the worst case for prediction.
    let mut state = 7u64;
    let mut mixed: Vec<u8> = (0..SIZE * SIZE / 8)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()
        })
        .collect();
    halves("BC6H random blocks", DecodeFormat::Bc6hUf16, &mixed);
    for block in mixed.as_chunks_mut::<16>().0 {
        block[0] = ((u32::from(block[0]) | 1) << (block[1] % 8)) as u8;
    }
    bytes("BC7 random modes", DecodeFormat::Bc7, &mixed, bcdec_rs::bc7);
    Ok(())
}
