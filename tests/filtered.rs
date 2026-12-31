use texture_compressor::{
    encode, refine_bc7_alpha_contours, refine_bc7_alpha_test, AlphaPolicy, Effort, Error, Format,
    ImageView, Settings,
};

// Read the payload through a decoder independent of the implementation.
fn decoded(blocks: &[u8], w: usize, h: usize) -> Vec<[u8; 4]> {
    let mut image = vec![[0; 4]; w * h];
    for (i, b) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let mut data = [0; 64];
        bcdec_rs::bc7(b, &mut data, 16);
        let x = 4 * (i % w.div_ceil(4));
        let y = 4 * (i / w.div_ceil(4));
        for dy in 0..4.min(h - y) {
            for dx in 0..4.min(w - x) {
                let j = 4 * (4 * dy + dx);
                image[(y + dy) * w + x + dx].copy_from_slice(&data[j..j + 4]);
            }
        }
    }
    image
}

// Use exact dyadic coordinates and floating point interpolation, visiting
// each cell once across the whole image, including shared block edges.
fn misses(src: &[u8], img: &[[u8; 4]], w: usize, t: u8, n: usize) -> usize {
    let mut count = 0;
    for y in 0..src.len() / w - 1 {
        for x in 0..w - 1 {
            let i = y * w + x;
            let ids = [i, i + 1, i + w, i + w + 1];
            for dy in 0..n {
                for dx in 0..n {
                    let u = (dx as f64 + 0.5) / n as f64;
                    let v = (dy as f64 + 0.5) / n as f64;
                    let hit = |[a, b, c, d]: [u8; 4]| {
                        let [a, b, c, d] = [a, b, c, d].map(f64::from);
                        (1. - v) * ((1. - u) * a + u * b) + v * ((1. - u) * c + u * d)
                            >= f64::from(t) - 0.5
                    };
                    count += usize::from(hit(ids.map(|i| src[i])) != hit(ids.map(|i| img[i][3])));
                }
            }
        }
    }
    count
}

#[test]
fn crossing_exists_only_between_blocks_in_both_orientations() {
    // All selectors use the first endpoint in these unrotated mode 5 blocks.
    let uniform = |a: u8| (32u128 | (u128::from(a) << 50)).to_le_bytes();
    for (w, h) in [(7, 2), (2, 7), (8, 4), (4, 8)] {
        let mut blocks = [uniform(0), uniform(200)].concat();
        let stride = w * 4 + 7;
        let mut data = vec![0xff; stride * (h - 1) + w * 4];
        let mut src = vec![0; w * h];
        for i in 0..w * h {
            let a = if i % w >= 4 || i / w >= 4 { 204 } else { 0 };
            data[(i / w) * stride + (i % w) * 4 + 3] = a;
            src[i] = a;
        }
        let view = ImageView::rgba8(&data, w as u32, h as u32, stride).unwrap();
        let prior = decoded(&blocks, w, h);
        let old = misses(&src, &prior, w, 128, 4);
        assert!(old > 0);
        blocks.extend_from_slice(&[0x91; 23]);
        assert_eq!(refine_bc7_alpha_test(view, 128, &mut blocks), Ok(1));
        assert_eq!(blocks[32..], [0x91; 23]);
        let next = decoded(&blocks[..32], w, h);
        assert_eq!(misses(&src, &next, w, 128, 4), 0);
        assert!(misses(&src, &next, w, 128, 8) <= misses(&src, &prior, w, 128, 8));
        assert_eq!(next.iter().map(|p| p[3]).collect::<Vec<_>>(), src);
    }
}

#[test]
fn independent_grid_and_colour_checks_on_partial_blocks() {
    for (contour, refine) in [
        (
            false,
            refine_bc7_alpha_test as fn(ImageView<'_>, u8, &mut [u8]) -> Result<usize, Error>,
        ),
        (true, refine_bc7_alpha_contours),
    ] {
        let (w, h) = (13, 11);
        for seed in 0..8 {
            let data: Vec<_> = (0..w * h)
                .flat_map(|i| {
                    let v = (i * 17 + seed * 283 + i * i * 11) as u8;
                    let a = match (i + seed) % 7 {
                        0 => 0,
                        1 => 255,
                        _ => v,
                    };
                    [v / 3, (i * 45) as u8, 17, a]
                })
                .collect();
            let view = ImageView::rgba8(&data, w as u32, h as u32, 4 * w).unwrap();
            let src: Vec<u8> = data.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
            let t = [1, 17, 63, 95, 128, 173, 239, 255][seed];
            let config = Settings::new(Format::Bc7, Effort::Fast)
                .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold: t });
            let mut bytes = encode(view, &config).unwrap();
            let mut repeat = bytes.clone();
            let old = decoded(&bytes, w, h);
            let count = refine(view, t, &mut bytes).unwrap();
            assert_eq!(refine(view, t, &mut repeat), Ok(count));
            assert_eq!(bytes, repeat);
            let new = decoded(&bytes, w, h);
            let mut improved = false;
            for n in [4, 8] {
                let before = misses(&src, &old, w, t, n);
                let after = misses(&src, &new, w, t, n);
                assert!(after <= before);
                improved |= after < before;
            }
            if !contour {
                assert_eq!(improved, count > 0);
            }
            for i in 0..w * h {
                assert_eq!(old[i][..3], new[i][..3]);
                assert_eq!(new[i][3] >= t, src[i] >= t);
                assert!(src[i] != 0 || new[i][3] == 0);
            }
            for y in (0..h).step_by(4) {
                for x in (0..w).step_by(4) {
                    let error = |img: &[[u8; 4]]| {
                        let mut e = 0;
                        let mut peak = 0;
                        for row in y..h.min(y + 4) {
                            for col in x..w.min(x + 4) {
                                let i = row * w + col;
                                let d = src[i].abs_diff(img[i][3]);
                                e += u32::from(d).pow(2);
                                peak = peak.max(d);
                            }
                        }
                        (e, peak)
                    };
                    let (sse, peak) = error(&old);
                    let (next, high) = error(&new);
                    assert!(next <= sse && high <= peak);
                }
            }
        }
    }
}

#[test]
fn invalid_inputs_and_degenerate_grids_leave_buffers_alone() {
    let mut blocks = [0x40; 32];
    let wrong = ImageView::rg8(&[0; 64], 8, 4, 16).unwrap();
    let rgba = ImageView::rgba8(&[0; 128], 8, 4, 32).unwrap();
    let row = ImageView::rgba8(&[0; 32], 8, 1, 32).unwrap();
    assert_eq!(
        refine_bc7_alpha_test(wrong, 128, &mut blocks),
        Err(Error::UnsupportedPolicy)
    );
    assert_eq!(
        refine_bc7_alpha_test(rgba, 128, &mut blocks[..31]),
        Err(Error::ShortOutput)
    );
    assert_eq!(refine_bc7_alpha_test(rgba, 0, &mut blocks), Ok(0));
    assert_eq!(refine_bc7_alpha_test(row, 128, &mut blocks), Ok(0));
    let mismatched = ImageView::rgba8(&[255; 128], 8, 4, 32).unwrap();
    assert_eq!(refine_bc7_alpha_test(mismatched, 128, &mut blocks), Ok(0));
    assert_eq!(blocks, [0x40; 32]);
}

#[test]
fn contour_search_corrects_an_edge_missed_by_both_grids() {
    let source: Vec<u8> = (0..16).map(|i| if i % 8 < 4 { 0 } else { 202 }).collect();
    let rgba: Vec<_> = source.iter().flat_map(|&a| [0, 0, 0, a]).collect();
    let view = ImageView::rgba8(&rgba, 8, 2, 32).unwrap();
    let block = |a: u8| (32u128 | (u128::from(a) << 50)).to_le_bytes();
    let mut before = [block(0), block(199)].concat();
    let decoded_before = decoded(&before, 8, 2);
    for n in [4, 8] {
        assert_eq!(misses(&source, &decoded_before, 8, 128, n), 0);
    }
    assert!(misses(&source, &decoded_before, 8, 128, 64) > 0);
    assert_eq!(refine_bc7_alpha_test(view, 128, &mut before), Ok(0));
    let mut blocks = before.clone();
    blocks.extend_from_slice(&[0x5d; 4]);
    assert_eq!(refine_bc7_alpha_contours(view, 128, &mut blocks), Ok(1));
    assert_eq!(blocks[32..], [0x5d; 4]);
    let after = decoded(&blocks[..32], 8, 2);
    assert_eq!(misses(&source, &after, 8, 128, 64), 0);
    assert_eq!(after.iter().map(|p| p[3]).collect::<Vec<_>>(), source);
    assert_eq!(refine_bc7_alpha_contours(view, 128, &mut blocks), Ok(0));
}
