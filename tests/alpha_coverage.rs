use texture_compressor::{
    encode, encode_into, AlphaCoverage, AlphaPolicy, Effort, Error, Format, ImageView, Settings,
};

fn rgba(alphas: &[u8]) -> Vec<u8> {
    alphas
        .iter()
        .enumerate()
        .flat_map(|(i, &a)| [(i * 197) as u8, (i * 13 + 19) as u8, (i * 71) as u8, a])
        .collect()
}

fn coverage(alphas: &[u8], threshold: u8) -> AlphaCoverage {
    let data = rgba(alphas);
    let base = ImageView::rgba8(&data, alphas.len() as u32, 1, data.len()).unwrap();
    AlphaCoverage::from_base(base, threshold).unwrap()
}

#[test]
fn rank_and_round_against_a_sorted_reference_at_every_threshold() {
    // Omit final-row padding and make every padding byte opaque.
    let mut base = vec![255; 2 * 51 + 44];
    for y in 0..3 {
        for x in 0..11 {
            base[y * 51 + x * 4 + 3] = ((y * 11 + x) * 47) as u8;
        }
    }
    let base_image = ImageView::rgba8(&base, 11, 3, 51).unwrap();
    let mut src = vec![255; 2 * 23 + 20];
    for (i, &a) in [
        0, 0, 0, 1, 21, 21, 48, 87, 109, 127, 128, 200, 202, 254, 255,
    ]
    .iter()
    .enumerate()
    {
        src[i / 5 * 23 + i % 5 * 4 + 3] = a;
    }
    for t in 0..=255 {
        let c = AlphaCoverage::from_base(base_image, t).unwrap();
        let base_pass = (0..33).filter(|&i| (i * 47) as u8 >= t).count();
        let expected = ((base_pass * 15 + 16) / 33).min(if t == 0 { 15 } else { 12 });
        let mut mip = src.clone();
        assert_eq!(c.adjust_mip(&mut mip, 5, 3, 23).unwrap(), expected);
        let mut offsets: Vec<_> = (0..15).map(|i| i / 5 * 23 + i % 5 * 4 + 3).collect();
        offsets.sort_by_key(|&i| std::cmp::Reverse(src[i]));
        let mut reference = src.clone();
        for (rank, i) in offsets.into_iter().enumerate() {
            if rank < expected {
                reference[i] = src[i].max(t);
            } else {
                reference[i] = src[i].min(t - 1);
            }
        }
        // Ties may pick different pixels but must have the same minimum cost.
        let cost = |data: &[u8]| {
            data.iter()
                .zip(&src)
                .map(|(a, b)| u32::from(a.abs_diff(*b)))
                .sum::<u32>()
        };
        assert_eq!(cost(&mip), cost(&reference));
        assert_eq!(
            (0..15)
                .filter(|&i| mip[i / 5 * 23 + i % 5 * 4 + 3] >= t)
                .count(),
            expected
        );
        for (i, (&a, &b)) in src.iter().zip(&mip).enumerate() {
            if i % 23 >= 20 || i % 23 % 4 != 3 || a == 0 {
                assert_eq!(a, b);
            }
        }
        let once = mip.clone();
        assert_eq!(c.adjust_mip(&mut mip, 5, 3, 23).unwrap(), expected);
        assert_eq!(mip, once);
    }
}

#[test]
fn sparse_silhouettes_ties_and_tiny_mips() {
    let adjust = |base: &[u8], alpha: &[u8]| {
        let mut data = rgba(alpha);
        let pass = coverage(base, 128)
            .adjust_mip(&mut data, 1, alpha.len() as u32, 4)
            .unwrap();
        let output: Vec<_> = data.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        assert_eq!(pass, output.iter().filter(|&&a| a >= 128).count());
        output
    };
    assert_eq!(
        adjust(&[255, 0, 0, 0], &[12; 8]),
        [12, 128, 12, 12, 12, 128, 12, 12]
    );
    assert_eq!(adjust(&[0, 255], &[127]), [128]); // exactly half rounds up
    assert_eq!(adjust(&[255, 0, 0], &[192]), [127]);
    assert_eq!(adjust(&[255], &[0, 0, 1, 0]), [0, 0, 128, 0]);
    assert_eq!(adjust(&[0], &[255, 140, 90, 0]), [127, 127, 90, 0]);
    assert_eq!(adjust(&[255], &[0]), [0]);
    assert_eq!(adjust(&[0], &[0]), [0]);
}

#[test]
fn invalid_inputs_are_rejected_before_writing() {
    for image in [
        ImageView::r8(&[0], 1, 1, 1).unwrap(),
        ImageView::rg8(&[0; 2], 1, 1, 2).unwrap(),
    ] {
        assert_eq!(
            AlphaCoverage::from_base(image, 128),
            Err(Error::UnsupportedPolicy)
        );
    }
    let c = coverage(&[0], 128);
    let mut buf = [255; 8];
    for (w, h, stride, expected) in [
        (0, 1, 4, Error::EmptyImage),
        (2, 1, 7, Error::InvalidStride),
        (2, 2, 8, Error::ShortInput),
        (1, 2, usize::MAX, Error::Overflow),
    ] {
        assert_eq!(c.adjust_mip(&mut buf, w, h, stride), Err(expected));
        assert_eq!(buf, [255; 8]);
    }
    for format in [
        Format::Bc1,
        Format::Bc3,
        Format::Bc4,
        Format::Bc5,
        Format::Bc6hUf16,
        Format::Bc6hSf16,
    ] {
        let settings = Settings::new(format, Effort::Fast).with_alpha(c.policy());
        let image = ImageView::rgba8(&buf, 1, 1, 4).unwrap();
        assert_eq!(encode(image, &settings), Err(Error::UnsupportedPolicy));
    }
}

fn check_pixels(src: &[u8], width: usize, height: usize, stride: usize, t: u8, effort: Effort) {
    let image = ImageView::rgba8(src, width as u32, height as u32, stride).unwrap();
    let settings = Settings::new(Format::Bc7, effort)
        .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold: t });
    let encoded = encode(image, &settings).unwrap();
    if t == 0 {
        assert_eq!(
            encoded,
            encode(image, &settings.with_alpha(AlphaPolicy::PreserveZeroAlpha)).unwrap()
        );
    }
    #[cfg(feature = "parallel")]
    if width > 4 {
        assert_eq!(
            encoded,
            texture_compressor::encode_parallel(image, &settings).unwrap()
        );
    }
    for (index, block) in encoded.as_chunks::<16>().0.iter().enumerate() {
        let mut decoded = [0; 64];
        bcdec_rs::bc7(block, &mut decoded, 16);
        let mut isolated = [0; 64];
        for i in 0..16 {
            let x = (index % width.div_ceil(4) * 4 + i % 4).min(width - 1);
            let y = (index / width.div_ceil(4) * 4 + i / 4).min(height - 1);
            let start = y * stride + x * 4;
            isolated[i * 4..][..4].copy_from_slice(&src[start..start + 4]);
            let (a, b) = (src[start + 3], decoded[i * 4 + 3]);
            assert_eq!(
                a >= t,
                b >= t,
                "{effort:?} ({x},{y}) threshold {t}, {a} -> {b}"
            );
            if a == 0 {
                assert_eq!(b, 0);
            }
        }
        if width > 4 {
            let block_image = ImageView::rgba8(&isolated, 4, 4, 16).unwrap();
            let mut out = [0; 16];
            encode_into(block_image, &settings, &mut out).unwrap();
            assert_eq!(block, &out);
            if isolated.as_chunks::<4>().0.iter().all(|p| p[3] == 255) {
                assert_eq!(
                    block.as_slice(),
                    encode(block_image, &settings.with_alpha(AlphaPolicy::Opaque)).unwrap()
                );
            }
        }
    }
}

#[test]
fn every_byte_cutoff_decodes_on_the_correct_side() {
    for t in 0u8..=255 {
        let alpha = [
            0,
            255,
            127,
            128,
            t,
            t.saturating_sub(1),
            t.saturating_add(1),
            1,
            231,
            254,
            t,
            98,
            76,
            134,
            13,
            23,
        ];
        for effort in [Effort::Fast, Effort::Quality] {
            check_pixels(&rgba(&alpha), 4, 4, 16, t, effort);
        }
    }
}

#[test]
fn mixed_batches_and_padded_mips_preserve_the_mask_at_all_efforts() {
    for t in [0u8, 1, 17, 127, 128, 254, 255] {
        let mut data = vec![255; 6 * 155 + 37 * 4];
        for y in 0..7 {
            for x in 0..37 {
                let i = y * 37 + x;
                let a = match x / 4 {
                    0 => 255,
                    1 => 0,
                    2 => t,
                    3 => t.saturating_sub(1),
                    4 => (i * 71) as u8,
                    5 => 1,
                    _ => [t.saturating_sub(1), t, 0, 255, 17][i % 5],
                };
                data[y * 155 + 4 * x..][..4].copy_from_slice(&[
                    (i * 67) as u8,
                    (i * 149) as u8,
                    (i * 37 + 3) as u8,
                    a,
                ]);
            }
        }
        let c = coverage(&[0, 255, 255], t);
        for effort in [Effort::Fast, Effort::Balanced, Effort::Quality] {
            check_pixels(&data, 37, 7, 155, t, effort);
            let mut adjusted = data.clone();
            c.adjust_mip(&mut adjusted, 37, 7, 155).unwrap();
            check_pixels(&adjusted, 37, 7, 155, t, effort);
        }
    }
}

#[test]
fn legal_soft_edges_keep_gradient_precision() {
    // At this cutoff the exact-zero fit already classifies the entire edge
    // correctly. A free p-bit can still disqualify mode 6 on mixed blocks.
    let mut source = Vec::new();
    let ramp = [
        0, 0, 0, 0, 1, 4, 17, 47, 91, 150, 201, 237, 254, 255, 255, 255, 255,
    ];
    for y in 0..64 {
        for x in 0..64 {
            source.extend_from_slice(&[
                (x * 4) as u8,
                (y * 4) as u8,
                ((x + y) * 2) as u8,
                ramp[(x + 3 * y) % 17],
            ]);
        }
    }
    let view = ImageView::rgba8(&source, 64, 64, 256).unwrap();
    let settings = Settings::new(Format::Bc7, Effort::Quality)
        .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold: 128 });
    let encoded = encode(view, &settings).unwrap();
    let mut err = 0u64;
    for (i, block) in encoded.as_chunks::<16>().0.iter().enumerate() {
        let mut pixels = [0; 64];
        bcdec_rs::bc7(block, &mut pixels, 16);
        for (j, p) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let x = (i % 16) * 4 + j % 4;
            let y = (i / 16) * 4 + j / 4;
            let a = source[(y * 64 + x) * 4 + 3];
            assert_eq!(a >= 128, p[3] >= 128);
            if a == 0 {
                assert_eq!(p[3], 0)
            }
            err += u64::from(a.abs_diff(p[3])).pow(2);
        }
    }
    // A four-unit alpha RMSE leaves headroom over the zero-only fit (2.52).
    // Losing the constrained mode 6 fit raised the measured RMSE to 6.99.
    assert!(err <= 64 * 64 * 16, "alpha SSE {err}");
}
