//! Whole-image decoding of arbitrary bytes in every format, size and stride.
//!
//! Layout: format, width, height, stride padding, output shortfall, blocks.
//! Checks the errors, that row padding stays untouched, and every visible
//! texel against `bcdec_rs`.
#![no_main]
use libfuzzer_sys::fuzz_target;
use texture_compressor::{decode_hdr_into, decode_into, DecodeFormat, Error};

const FORMATS: [DecodeFormat; 11] = [
    DecodeFormat::Bc1,
    DecodeFormat::Bc1Opaque,
    DecodeFormat::Bc2,
    DecodeFormat::Bc3,
    DecodeFormat::Bc4,
    DecodeFormat::Bc4Snorm,
    DecodeFormat::Bc5,
    DecodeFormat::Bc5Snorm,
    DecodeFormat::Bc7,
    DecodeFormat::Bc6hUf16,
    DecodeFormat::Bc6hSf16,
];

struct Case<'a> {
    blocks: &'a [u8],
    format: DecodeFormat,
    width: usize,
    height: usize,
    stride: usize,
    shortfall: usize,
}
fn check<T: Copy + PartialEq + std::fmt::Debug>(
    case: &Case,
    fill: T,
    zero: T,
    run: impl Fn(&mut [T]) -> Result<(), Error>,
    reference: impl Fn(&[u8], &mut [T], usize),
    same: impl Fn(T, T) -> bool,
) {
    let &Case {
        blocks,
        format,
        width,
        height,
        stride,
        shortfall,
    } = case;
    let (c, size) = (format.channels(), format.block_size());
    let extent = (height - 1) * stride + width * c;
    let mut out = vec![fill; extent.saturating_sub(shortfall)];
    let result = run(&mut out);
    let needed = format.encoded_len(width as u32, height as u32).unwrap();
    if blocks.len() < needed || shortfall > 0 {
        let expected = if blocks.len() < needed {
            Error::ShortInput
        } else {
            Error::ShortOutput
        };
        assert_eq!(result, Err(expected));
        assert!(out.iter().all(|&v| v == fill));
        return;
    }
    assert_eq!(result, Ok(()));
    let columns = width.div_ceil(4);
    let pitch = columns * 4 * c;
    let mut full = vec![zero; pitch * height.next_multiple_of(4)];
    for (i, block) in blocks[..needed].chunks_exact(size).enumerate() {
        reference(
            block,
            &mut full[i / columns * 4 * pitch + i % columns * 4 * c..],
            pitch,
        );
    }
    for (y, row) in out.chunks(stride).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            if x < width * c {
                assert!(same(v, full[y * pitch + x]), "{format:?} {x} {y}");
            } else {
                assert_eq!(v, fill, "padding");
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&[format, width, height, padding, shortfall], blocks)) = data.split_first_chunk()
    else {
        return;
    };
    let format = FORMATS[usize::from(format) % FORMATS.len()];
    let (width, height) = (usize::from(width) % 21 + 1, usize::from(height) % 21 + 1);
    let stride = width * format.channels() + usize::from(padding) % 9;
    // Most inputs get a buffer that fits.
    let shortfall = usize::from(shortfall.saturating_sub(250));
    let case = Case {
        blocks,
        format,
        width,
        height,
        stride,
        shortfall,
    };
    let (w, h) = (width as u32, height as u32);
    if matches!(format, DecodeFormat::Bc6hUf16 | DecodeFormat::Bc6hSf16) {
        let signed = format == DecodeFormat::Bc6hSf16;
        check(
            &case,
            0x5a5a,
            0,
            |out| decode_hdr_into(blocks, format, w, h, out, stride),
            |block, out: &mut [u16], pitch| bcdec_rs::bc6h_half(block, out, pitch, signed),
            // bcdec_rs drops the sign of a zero.
            |a, b| a == b || (a == 0x8000 && b == 0),
        );
        return;
    }
    let reference = |block: &[u8], out: &mut [u8], pitch: usize| {
        let mut block = block.to_vec();
        if matches!(format, DecodeFormat::Bc4Snorm | DecodeFormat::Bc5Snorm) {
            // bcdec_rs clamps -128 before comparing endpoints, Direct3D after.
            for half in block.as_chunks_mut::<8>().0 {
                if half[..2] == [0x81, 0x80] {
                    half.fill(0);
                    half[..2].fill(0x81);
                }
            }
        }
        match format {
            DecodeFormat::Bc1 => bcdec_rs::bc1(&block, out, pitch),
            DecodeFormat::Bc1Opaque => {
                bcdec_rs::bc1(&block, out, pitch);
                for row in out.chunks_mut(pitch).take(4) {
                    row[..16]
                        .iter_mut()
                        .skip(3)
                        .step_by(4)
                        .for_each(|a| *a = 255);
                }
            }
            DecodeFormat::Bc2 => bcdec_rs::bc2(&block, out, pitch),
            DecodeFormat::Bc3 => bcdec_rs::bc3(&block, out, pitch),
            DecodeFormat::Bc4 => bcdec_rs::bc4(&block, out, pitch, false),
            DecodeFormat::Bc4Snorm => bcdec_rs::bc4(&block, out, pitch, true),
            DecodeFormat::Bc5 => bcdec_rs::bc5(&block, out, pitch, false),
            DecodeFormat::Bc5Snorm => bcdec_rs::bc5(&block, out, pitch, true),
            _ => bcdec_rs::bc7(&block, out, pitch),
        }
    };
    check(
        &case,
        0x5a,
        0,
        |out| decode_into(blocks, format, w, h, out, stride),
        reference,
        |a, b| a == b,
    );
});
