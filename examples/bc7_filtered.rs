//! Measure bilinear alpha-test changes on a complete BC7 mip chain.
//! Run with `cargo run --release --example bc7_filtered`.
//! Append a packed, straight-alpha RGBA8 file and its width and height.
mod foliage;
use foliage::{base, box_filter, decoded_counts, CUTOFF};
use std::error::Error;
use texture_compressor::{
    decode, encode, refine_bc7_alpha_contours, refine_bc7_alpha_test, AlphaPolicy, Effort, Format,
    ImageView, Settings,
};

fn changes(src: &[u8], dst: &[u8], w: usize, h: usize, n: usize) -> usize {
    let mut flips = 0;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = y * w + x;
            let ids = [i, i + 1, i + w, i + w + 1];
            let alphas = |img: &[u8]| ids.map(|k| f64::from(img[4 * k + 3]));
            let a = alphas(src);
            let b = alphas(dst);
            if a == b {
                continue;
            }
            for v in 0..n {
                for u in 0..n {
                    let fx = (u as f64 + 0.5) / n as f64;
                    let fy = (v as f64 + 0.5) / n as f64;
                    let passes = |[a, b, c, d]: [f64; 4]| {
                        (a * (1. - fx) + b * fx) * (1. - fy) + (c * (1. - fx) + d * fx) * fy
                            >= f64::from(CUTOFF) - 0.5
                    };
                    flips += usize::from(passes(a) != passes(b));
                }
            }
        }
    }
    flips
}

fn compare(name: &str, pixels: &[u8], width: usize, height: usize) -> Result<(), Box<dyn Error>> {
    let policy = AlphaPolicy::PreserveAlphaTest { threshold: CUTOFF };
    let config = Settings::new(Format::Bc7, Effort::Quality).with_alpha(policy);
    let (mut w, mut h) = (width, height);
    loop {
        let mip = box_filter(pixels, (width, height), w, h);
        let view = ImageView::rgba8(&mip, w as u32, h as u32, w * 4)?;
        let encoded = encode(view, &config)?;
        for contour in [false, true] {
            let mut blocks = encoded.clone();
            let pass = if contour { "contour" } else { "grid" };
            let before = decode(&blocks, Format::Bc7, w as u32, h as u32)?;
            let refine = if contour {
                refine_bc7_alpha_contours
            } else {
                refine_bc7_alpha_test
            };
            let count = refine(view, CUTOFF, &mut blocks)?;
            let after = decode(&blocks, Format::Bc7, w as u32, h as u32)?;
            assert_eq!(decoded_counts(&blocks, &mip, w, h, policy).1, 0);
            assert!(before
                .as_chunks::<4>()
                .0
                .iter()
                .zip(after.as_chunks::<4>().0)
                .all(|(a, b)| a[..3] == b[..3]));
            for n in [4, 8, 5, 7] {
                let a = changes(&mip, &before, w, h, n);
                let b = changes(&mip, &after, w, h, n);
                // The odd sample grids are independent of both fits.
                if n == 4 || n == 8 {
                    assert!(b <= a);
                }
                println!("{name},{pass},{w},{h},{count},{n},{a},{b}");
            }
        }
        if w == 1 && h == 1 {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    println!("image,pass,width,height,changed_blocks,grid,before,after");
    match args.as_slice() {
        [] => {
            for kind in ["fern", "grass"] {
                compare(kind, &base(kind, 97, 65), 97, 65)?;
            }
        }
        [file, w, h] => {
            let w = w.to_str().ok_or("invalid width")?.parse::<u32>()?;
            let h = h.to_str().ok_or("invalid height")?.parse::<u32>()?;
            let data = std::fs::read(file)?;
            let stride = (w as usize).checked_mul(4).ok_or("row overflow")?;
            ImageView::rgba8(&data, w, h, stride)?;
            if stride * h as usize != data.len() {
                return Err("expected exactly one packed RGBA8 image".into());
            }
            compare("input", &data, w as usize, h as usize)?;
        }
        _ => return Err("usage: bc7_filtered [image.rgba width height]".into()),
    }
    Ok(())
}
