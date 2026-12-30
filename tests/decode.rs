//! Decoders against `bcdec_rs`, plus image layout and errors.
use texture_compressor::*;

const BYTES: [DecodeFormat; 9] = [
    DecodeFormat::Bc1,
    DecodeFormat::Bc1Opaque,
    DecodeFormat::Bc2,
    DecodeFormat::Bc3,
    DecodeFormat::Bc4,
    DecodeFormat::Bc4Snorm,
    DecodeFormat::Bc5,
    DecodeFormat::Bc5Snorm,
    DecodeFormat::Bc7,
];
const HDR: [DecodeFormat; 2] = [DecodeFormat::Bc6hUf16, DecodeFormat::Bc6hSf16];

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let words = (0..len.div_ceil(8)).flat_map(|_| self.next().to_le_bytes());
        words.take(len).collect()
    }
}

/// Decode a whole number of blocks with `bcdec_rs`, corrected where it
/// departs from the format definition.
fn reference(blocks: &[u8], format: DecodeFormat, width: usize, height: usize) -> Vec<u8> {
    let (size, c) = (format.block_size(), format.channels());
    let mut out = vec![0; width * height * c];
    let pitch = width * c;
    for (i, block) in blocks.chunks_exact(size).enumerate() {
        let at = i / (width / 4) * 4 * pitch + i % (width / 4) * 4 * c;
        let dst = &mut out[at..];
        match format {
            DecodeFormat::Bc1 => bcdec_rs::bc1(block, dst, pitch),
            DecodeFormat::Bc1Opaque => {
                bcdec_rs::bc1(block, dst, pitch);
                for y in 0..4 {
                    for x in 0..4 {
                        dst[y * pitch + x * 4 + 3] = 255;
                    }
                }
            }
            DecodeFormat::Bc2 => bcdec_rs::bc2(block, dst, pitch),
            DecodeFormat::Bc3 => bcdec_rs::bc3(block, dst, pitch),
            DecodeFormat::Bc4 => bcdec_rs::bc4(block, dst, pitch, false),
            DecodeFormat::Bc5 => bcdec_rs::bc5(block, dst, pitch, false),
            DecodeFormat::Bc4Snorm | DecodeFormat::Bc5Snorm => {
                // bcdec_rs turns -128 into -127 before comparing the endpoints.
                // Direct3D compares them as stored, which only matters for the
                // pair (-127, -128): every code then means -127.
                let mut block = block.to_vec();
                for half in block.as_chunks_mut::<8>().0 {
                    if half[..2] == [0x81, 0x80] {
                        half.fill(0);
                        half[..2].fill(0x81);
                    }
                }
                if c == 1 {
                    bcdec_rs::bc4(&block, dst, pitch, true);
                } else {
                    bcdec_rs::bc5(&block, dst, pitch, true);
                }
            }
            _ => bcdec_rs::bc7(block, dst, pitch),
        }
    }
    out
}
fn reference_hdr(blocks: &[u8], format: DecodeFormat, width: usize, height: usize) -> Vec<u16> {
    let mut out = vec![0; width * height * 3];
    for (i, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let at = i / (width / 4) * 12 * width + i % (width / 4) * 12;
        let signed = format == DecodeFormat::Bc6hSf16;
        bcdec_rs::bc6h_half(block, &mut out[at..], width * 3, signed);
    }
    out
}
/// Khronos keeps the sign of a value that scales to zero; `bcdec_rs` and the
/// Direct3D sample code drop it. Both are the number zero.
fn same_halves(actual: &[u16], expected: &[u16]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(a == e || (a == 0x8000 && e == 0), "{i}: {a:#x} {e:#x}");
    }
}

#[test]
fn random_blocks_match_bcdec() {
    // 131,072 blocks per format.
    let (width, height) = (2048, 1024);
    let count = width * height / 16;
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for format in BYTES {
        let mut blocks = random.bytes(count * format.block_size());
        if format == DecodeFormat::Bc7 {
            // Random first bytes rarely select the high modes; use all equally.
            for (i, block) in blocks.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let mode = i % 9;
                block[0] = ((u32::from(block[0]) | 1) << mode) as u8;
            }
        } else if format.channels() < 4 {
            blocks[..2].copy_from_slice(&[0x81, 0x80]);
        }
        let actual = decode(&blocks, format, width as u32, height as u32).unwrap();
        // Not assert_eq: a failure would print megabytes.
        let expected = reference(&blocks, format, width, height);
        let first = actual.iter().zip(&expected).position(|(a, e)| a != e);
        assert_eq!((actual.len(), first), (expected.len(), None), "{format:?}");
    }
    const TAGS: [u8; 18] = [
        0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31,
    ];
    for format in HDR {
        let mut blocks = random.bytes(count * 16);
        for (i, block) in blocks.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let tag = TAGS[i % 18];
            let keep = if tag < 2 { !3 } else { !31 };
            block[0] = block[0] & keep | tag;
        }
        let actual = decode_hdr(&blocks, format, width as u32, height as u32).unwrap();
        same_halves(&actual, &reference_hdr(&blocks, format, width, height));
    }
}

#[test]
fn encoded_images_match_bcdec() {
    const SIZE: usize = 64;
    let mut random = Random(77);
    let rgba: Vec<u8> = (0..SIZE * SIZE)
        .flat_map(|i| {
            let (x, y) = (i % SIZE, i / SIZE);
            let noise = random.next() as usize % 24;
            [x * 3 + noise, y * 3, (x ^ y) * 4, (x + y) * 2].map(|v| v as u8)
        })
        .collect();
    let image = ImageView::rgba8(&rgba, SIZE as u32, SIZE as u32, SIZE * 4).unwrap();
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        for format in [
            Format::Bc1,
            Format::Bc3,
            Format::Bc4,
            Format::Bc5,
            Format::Bc7,
        ] {
            let mut settings = Settings::new(format, effort);
            if format == Format::Bc1 {
                settings = settings.with_alpha(AlphaPolicy::PunchThrough { threshold: 64 });
            }
            let blocks = encode(image, &settings).unwrap();
            let actual = decode(&blocks, format, SIZE as u32, SIZE as u32).unwrap();
            assert!(
                actual == reference(&blocks, format.into(), SIZE, SIZE),
                "{format:?} {effort:?}"
            );
        }
    }
    let rgb: Vec<f32> = rgba
        .iter()
        .take(SIZE * SIZE * 3)
        .map(|&v| (f32::from(v) - 100.0) * 0.25)
        .collect();
    let image = HdrImageView::rgb_f32(&rgb, SIZE as u32, SIZE as u32, SIZE * 3).unwrap();
    for format in [Format::Bc6hUf16, Format::Bc6hSf16] {
        let blocks = encode_hdr(image, &Settings::new(format, Effort::Fast)).unwrap();
        let actual = decode_hdr(&blocks, format, SIZE as u32, SIZE as u32).unwrap();
        same_halves(&actual, &reference_hdr(&blocks, format.into(), SIZE, SIZE));
    }
}

/// Every size decodes to the corner of the padded image, and only visible
/// texels are written.
#[test]
fn partial_blocks_strides_and_untouched_padding() {
    let mut random = Random(5);
    for width in [1usize, 3, 4, 5, 8, 13] {
        for height in [1usize, 2, 4, 7, 9] {
            let (w, h) = (width as u32, height as u32);
            let (full_w, full_h) = (width.next_multiple_of(4), height.next_multiple_of(4));
            for format in BYTES {
                let c = format.channels();
                let blocks = random.bytes(format.encoded_len(w, h).unwrap());
                let full = decode(&blocks, format, full_w as u32, full_h as u32).unwrap();
                let crop: Vec<u8> = full
                    .chunks_exact(full_w * c)
                    .take(height)
                    .flat_map(|row| &row[..width * c])
                    .copied()
                    .collect();
                assert_eq!(decode(&blocks, format, w, h).unwrap(), crop, "{format:?}");

                let stride = width * c + 5;
                let mut out = vec![0xa5; stride * height + 9];
                decode_into(&blocks, format, w, h, &mut out, stride).unwrap();
                let mut expected = vec![0xa5; out.len()];
                for (row, source) in expected.chunks_mut(stride).zip(crop.chunks(width * c)) {
                    row[..width * c].copy_from_slice(source);
                }
                assert_eq!(out, expected, "{format:?} {width}x{height}");
                #[cfg(feature = "parallel")]
                {
                    out.fill(0xa5);
                    decode_into_parallel(&blocks, format, w, h, &mut out, stride).unwrap();
                    assert_eq!(out, expected, "{format:?} {width}x{height}");
                    assert_eq!(decode_parallel(&blocks, format, w, h).unwrap(), crop);
                }
            }
            for format in HDR {
                let blocks = random.bytes(format.encoded_len(w, h).unwrap());
                let full = decode_hdr(&blocks, format, full_w as u32, full_h as u32).unwrap();
                let stride = width * 3 + 2;
                let mut expected = vec![7; stride * height];
                for (row, source) in expected.chunks_mut(stride).zip(full.chunks(full_w * 3)) {
                    row[..width * 3].copy_from_slice(&source[..width * 3]);
                }
                let mut out = vec![7; stride * height];
                decode_hdr_into(&blocks, format, w, h, &mut out, stride).unwrap();
                assert_eq!(out, expected, "{format:?} {width}x{height}");
                #[cfg(feature = "parallel")]
                {
                    out.fill(7);
                    decode_hdr_into_parallel(&blocks, format, w, h, &mut out, stride).unwrap();
                    assert_eq!(out, expected, "{format:?} {width}x{height}");
                    assert_eq!(
                        decode_hdr_parallel(&blocks, format, w, h).unwrap(),
                        decode_hdr(&blocks, format, w, h).unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn errors_leave_the_output_alone() {
    let mut out = [9; 100];
    for format in BYTES {
        let row = 5 * format.channels();
        let len = format.encoded_len(5, 5).unwrap();
        assert_eq!(len, 4 * format.block_size());
        assert_eq!(format.decoded_len(5, 5), Ok(row * 5));
        let blocks = vec![0; len];
        for (blocks, width, out_len, stride, error) in [
            (&blocks[..len - 1], 5, 100, row, Error::ShortInput),
            (&blocks[..], 5, row * 5 - 1, row, Error::ShortOutput),
            (&blocks[..], 5, 100, row - 1, Error::InvalidStride),
            (&blocks[..], 0, 100, row, Error::EmptyImage),
            (&blocks[..], 5, 100, usize::MAX, Error::Overflow),
        ] {
            let result = decode_into(blocks, format, width, 5, &mut out[..out_len], stride);
            assert_eq!(result, Err(error), "{format:?}");
        }
        // A huge size with little data fails before anything is allocated.
        let huge = decode(&blocks, format, u32::MAX, u32::MAX);
        assert!(matches!(huge, Err(Error::ShortInput | Error::Overflow)));
        assert_eq!(
            decode_hdr(&blocks, format, 5, 5),
            Err(Error::UnsupportedFormat)
        );
    }
    assert_eq!(out, [9; 100]);
    for format in HDR {
        assert_eq!(
            decode(&[0; 16], format, 4, 4),
            Err(Error::UnsupportedFormat)
        );
        assert_eq!(decode_hdr(&[0; 15], format, 4, 4), Err(Error::ShortInput));
    }
}

#[test]
fn reserved_modes_are_zero() {
    let mut block = [255; 16];
    block[0] = 0;
    assert_eq!(decode(&block, Format::Bc7, 4, 4).unwrap(), [0; 64]);
    for tag in [19, 23, 27, 31] {
        block[0] = 0xe0 | tag;
        for format in HDR {
            assert_eq!(decode_hdr(&block, format, 4, 4).unwrap(), [0; 48]);
        }
    }
}

#[test]
fn opaque_bc1_makes_the_transparent_texel_black() {
    // Equal endpoints select the three-colour palette; code 3 is its black.
    let block = [0xff, 0xff, 0xff, 0xff, 0b1100, 0, 0, 0];
    assert_eq!(decode_bc1(&block)[..2], [[255; 4], [0; 4]]);
    assert_eq!(decode_bc1_opaque(&block)[..2], [[255; 4], [0, 0, 0, 255]]);
}
