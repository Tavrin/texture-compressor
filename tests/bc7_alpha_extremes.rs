use texture_compressor::{encode, AlphaPolicy, Effort, Format, ImageView, Settings};

#[test]
fn preserves_zero_alpha_without_erasing_soft_alpha_or_hidden_colour() {
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        for kind in 0..4 {
            let rgba: Vec<u8> = (0..64 * 64)
                .flat_map(|i| {
                    let alpha = match kind {
                        0 => 0,
                        1 => 255,
                        2 => {
                            if i % 3 == 0 {
                                0
                            } else {
                                255
                            }
                        }
                        _ => [0, 1, 4, 31, 100, 170, 254, 255][i % 8],
                    };
                    [
                        (i * 37) as u8,
                        (i * 71 + 19) as u8,
                        (i * 13 + 23) as u8,
                        alpha,
                    ]
                })
                .collect();
            let settings =
                Settings::new(Format::Bc7, effort).with_alpha(AlphaPolicy::PreserveZeroAlpha);
            let blocks = encode(ImageView::rgba8(&rgba, 64, 64, 256).unwrap(), &settings).unwrap();
            for (index, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
                let mut decoded = [0; 64];
                bcdec_rs::bc7(block, &mut decoded, 16);
                for pixel in 0..16 {
                    let x = index % 16 * 4 + pixel % 4;
                    let y = index / 16 * 4 + pixel / 4;
                    let expected = rgba[(y * 64 + x) * 4 + 3];
                    let actual = decoded[pixel * 4 + 3];
                    if expected == 0 || kind == 1 {
                        assert_eq!(actual, expected, "{effort:?}, kind {kind}, {x},{y}");
                    }
                }
                if kind == 0 {
                    assert!(decoded
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|p| p[..3].iter().any(|&c| c > 16)));
                }
            }
            if kind == 3 {
                let mut decoded = [0; 64];
                bcdec_rs::bc7(&blocks[..16], &mut decoded, 16);
                assert!(decoded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|p| (1..255).contains(&p[3])));
            }
            let first: Vec<_> = (0..4)
                .flat_map(|y| rgba[y * 256..y * 256 + 16].iter().copied())
                .collect();
            assert_eq!(
                encode(ImageView::rgba8(&first, 4, 4, 16).unwrap(), &settings).unwrap(),
                blocks[..16]
            );
        }
    }
}

#[test]
fn blocks_without_zero_alpha_use_the_ordinary_fit() {
    let rgba = (0..16)
        .flat_map(|i| {
            [
                (i * 37) as u8,
                (i * 71 + 19) as u8,
                (i * 13 + 23) as u8,
                (i * 17).max(1) as u8,
            ]
        })
        .collect::<Vec<_>>();
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        let image = ImageView::rgba8(&rgba, 4, 4, 16).unwrap();
        let ordinary = Settings::new(Format::Bc7, effort);
        let constrained = ordinary.with_alpha(AlphaPolicy::PreserveZeroAlpha);
        assert_eq!(
            encode(image, &ordinary).unwrap(),
            encode(image, &constrained).unwrap()
        );
    }
}

#[test]
fn zero_alpha_does_not_remove_mode6_gradient_precision() {
    let rgba = (0..16)
        .flat_map(|i| {
            [
                (60 + i * i / 2) as u8,
                (80 + i * 4) as u8,
                (140 - i * 3) as u8,
                (i * 17) as u8,
            ]
        })
        .collect::<Vec<_>>();
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        let settings =
            Settings::new(Format::Bc7, effort).with_alpha(AlphaPolicy::PreserveZeroAlpha);
        let encoded = encode(ImageView::rgba8(&rgba, 4, 4, 16).unwrap(), &settings).unwrap();
        let mut decoded = [0; 64];
        bcdec_rs::bc7(&encoded, &mut decoded, 16);
        assert_eq!(decoded[3], 0);
        let alpha_sse = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(decoded.as_chunks::<4>().0.iter())
            .map(|(s, d)| u32::from(s[3].abs_diff(d[3])).pow(2))
            .sum::<u32>();
        assert!(alpha_sse < 512, "{effort:?}: alpha SSE {alpha_sse}");
    }
}

#[test]
fn legacy_transparent_colour_policy_keeps_its_scoring() {
    // Only hidden RGB differs. Fast scores every texel for both old policies.
    // Balanced and Quality ignore that change only when explicitly requested.
    let cutout = |hidden| {
        let mut pixels = [[30, 67, 200, 255]; 16];
        for pixel in pixels.iter_mut().step_by(2) {
            *pixel = hidden;
        }
        pixels
    };
    let red = cutout([200, 10, 20, 0]);
    let green = cutout([10, 200, 20, 0]);
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        let encode_cutout = |pixels: &[[u8; 4]; 16], alpha| {
            let image = ImageView::rgba8(pixels.as_flattened(), 4, 4, 16).unwrap();
            let settings = Settings::new(Format::Bc7, effort).with_alpha(alpha);
            encode(image, &settings).unwrap()
        };
        let ordinary = encode_cutout(&red, AlphaPolicy::Opaque);
        let ignore = encode_cutout(&red, AlphaPolicy::IgnoreTransparentColour);
        assert_ne!(ordinary, encode_cutout(&green, AlphaPolicy::Opaque));
        if effort == Effort::Fast {
            assert_eq!(ordinary, ignore);
        } else {
            assert_ne!(ordinary, ignore);
            assert_eq!(
                ignore,
                encode_cutout(&green, AlphaPolicy::IgnoreTransparentColour)
            );
        }
    }
}

#[test]
fn rejects_zero_alpha_policy_for_every_other_format() {
    use texture_compressor::{encode_hdr, Error, HdrImageView};

    let image = ImageView::rgba8(&[0; 4], 1, 1, 4).unwrap();
    let hdr = HdrImageView::rgba_f32(&[0.; 4], 1, 1, 4).unwrap();
    let settings =
        |format| Settings::new(format, Effort::Fast).with_alpha(AlphaPolicy::PreserveZeroAlpha);
    for format in [Format::Bc1, Format::Bc3, Format::Bc4, Format::Bc5] {
        assert_eq!(
            encode(image, &settings(format)),
            Err(Error::UnsupportedPolicy)
        );
    }
    for format in [Format::Bc6hUf16, Format::Bc6hSf16] {
        assert_eq!(
            encode_hdr(hdr, &settings(format)),
            Err(Error::UnsupportedPolicy)
        );
    }
}

#[test]
fn exact_transparent_solids_keep_their_hidden_colour() {
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        let rgba = [101, 57, 193, 0].repeat(16);
        let image = ImageView::rgba8(&rgba, 4, 4, 16).unwrap();
        let ordinary = Settings::new(Format::Bc7, effort);
        let constrained = ordinary.with_alpha(AlphaPolicy::PreserveZeroAlpha);
        let block = encode(image, &constrained).unwrap();
        assert_eq!(block, encode(image, &ordinary).unwrap());
        let mut pixels = [0; 64];
        bcdec_rs::bc7(&block, &mut pixels, 16);
        assert_eq!(pixels.as_slice(), rgba);
    }
}

// Compare every live batch slot against a separately encoded, edge-replicated
// block. Padding is deliberately nonzero and the last row has no trailing bytes.
fn check_level(data: &[u8], w: usize, h: usize, stride: usize) {
    let image = ImageView::rgba8(data, w as u32, h as u32, stride).unwrap();
    for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
        let ordinary = Settings::new(Format::Bc7, effort);
        let constrained = ordinary.with_alpha(AlphaPolicy::PreserveZeroAlpha);
        let blocks = encode(image, &constrained).unwrap();
        #[cfg(feature = "parallel")]
        assert_eq!(
            blocks,
            texture_compressor::encode_parallel(image, &constrained).unwrap()
        );
        for (index, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
            let bx = index % w.div_ceil(4);
            let by = index / w.div_ceil(4);
            let mut src = [0u8; 64];
            for (i, dst) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = (bx * 4 + i % 4).min(w - 1);
                let y = (by * 4 + i / 4).min(h - 1);
                let off = y * stride + x * 4;
                dst.copy_from_slice(&data[off..off + 4]);
            }
            let single = ImageView::rgba8(&src, 4, 4, 16).unwrap();
            let settings = if src.as_chunks::<4>().0.iter().any(|p| p[3] == 0) {
                &constrained
            } else {
                &ordinary
            };
            assert_eq!(
                block.as_slice(),
                encode(single, settings).unwrap(),
                "{effort:?}, {w}x{h}, block {index}"
            );
            let mut decoded = [0; 64];
            bcdec_rs::bc7(block, &mut decoded, 16);
            for (i, (p, q)) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(decoded.as_chunks::<4>().0.iter())
                .enumerate()
            {
                if p[3] == 0 {
                    assert_eq!(q[3], 0, "{effort:?}, {w}x{h}, block {index}, texel {i}");
                }
            }
        }
    }
}

#[test]
fn every_zero_position_in_mixed_batches_padded_edges_and_mips() {
    // The first eight blocks alternate single-zero and nonzero blocks.
    // Over four block rows the zero visits all 16 positions, including
    // the anchor. The final two blocks exercise the partial batch.
    let (mut w, mut h) = (37usize, 17usize);
    let mut stride = w * 4 + 7;
    let mut data = vec![0xa5; stride * h - 7];
    for y in 0..h {
        for x in 0..w {
            let i = (y % 4) * 4 + x % 4;
            let block = x / 4;
            let alpha = if block >= 8
                || y == 16
                || (block.is_multiple_of(2) && i == (y / 4) * 4 + block / 2)
            {
                0
            } else if block % 4 == 1 {
                255
            } else {
                (1 + i * 16) as u8
            };
            let off = y * stride + x * 4;
            data[off..off + 4].copy_from_slice(&[
                (x * 53 + y * 7) as u8,
                (x * 13 + y * 71) as u8,
                (x * 29 + y * 31) as u8,
                alpha,
            ]);
        }
    }
    loop {
        check_level(&data, w, h, stride);
        if w == 1 && h == 1 {
            break;
        }
        // Filter source texels, then verify the zeros in this new input.
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let next_stride = nw * 4 + 7;
        let mut next = vec![0xa5; next_stride * nh - 7];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let sample = |dx: usize, dy: usize| {
                        u16::from(
                            data[(2 * y + dy).min(h - 1) * stride
                                + (2 * x + dx).min(w - 1) * 4
                                + c],
                        )
                    };
                    let sum = sample(0, 0) + sample(1, 0) + sample(0, 1) + sample(1, 1);
                    next[y * next_stride + x * 4 + c] = (sum / 4) as u8;
                }
            }
        }
        (w, h, stride, data) = (nw, nh, next_stride, next);
    }
}

#[test]
fn legacy_bc7_bytes_for_soft_edges_and_hard_cutouts() {
    // Blocks 28 and 31 of the 64x64 fixture in examples/identity.rs, with
    // bytes from the 0.2.4 encoder at 877e42c. Keep the two blocks together
    // to exercise a batch. The ramp has three different winning fits.
    let ramp = [
        17, 208, 221, 52, 132, 228, 124, 221, 219, 50, 249, 138, 223, 89, 224, 179,
    ];
    let hard = [
        179, 188, 53, 18, 3, 126, 6, 223, 39, 18, 180, 55, 36, 34, 101, 125,
    ];
    let mut rgba = [[0u8; 4]; 32];
    for (i, (r, h)) in ramp.into_iter().zip(hard).enumerate() {
        let (x, y) = (i % 4, i / 4);
        rgba[y * 8 + x] = [r, (x * 71) as u8, (y * 71) as u8, (x * 49 + y * 17) as u8];
        rgba[y * 8 + x + 4] = [
            h,
            h / 2,
            255 - h,
            if (x + y).is_multiple_of(2) { 0 } else { 255 },
        ];
    }
    let image = ImageView::rgba8(rgba.as_flattened(), 8, 4, 32).unwrap();
    let cutout = 0x901a_3450_3ef0_9b67_9867_4afd_1d76_6a73u128;
    for (effort, soft) in [
        (Effort::Fast, 0x808d_c3b5_02ae_0129_d606_7a8b_48c9_3736u128),
        (Effort::Balanced, 0xf0d1_022d_2c40_03aa_54ff_118d_f151_9ff5),
        (Effort::Quality, 0xf0d1_822d_2c40_03aa_54ff_110d_f151_9ff5),
    ] {
        let blocks = encode(image, &Settings::new(Format::Bc7, effort)).unwrap();
        assert_eq!(&blocks[..16], &soft.to_be_bytes(), "{effort:?} ramp");
        assert_eq!(&blocks[16..], &cutout.to_be_bytes(), "{effort:?} cutout");
    }
}
