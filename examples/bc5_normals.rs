//! Encode a positive-Z tangent-space normal map and its renormalized mips.
//! Input is packed, linear UNORM8 XY. Each byte represents 2*value/255-1.
//! Run `cargo run --release --example bc5_normals [-- normals.rg width height]`.
use std::error::Error;
use texture_compressor::{decode, encode, Bc45Fit, Effort, Format, ImageView, Settings};

type Normal = [f64; 3];

fn normalize(v: Normal) -> Normal {
    let len = v[0].hypot(v[1]).hypot(v[2]);
    if len < 1e-12 {
        [0., 0., 1.]
    } else {
        v.map(|c| c / len)
    }
}

fn normal(xy: &[u8; 2]) -> Normal {
    let [x, y] = xy.map(|v| 2. * f64::from(v) / 255. - 1.);
    normalize([x, y, (1. - x * x - y * y).max(0.).sqrt()])
}

fn mip(src: &[u8], base: (usize, usize), size: (usize, usize)) -> Vec<u8> {
    let (bw, bh) = base;
    let (w, h) = size;
    let mut out = Vec::with_capacity(w * h * 2);
    // Filter in vector space. Each mip uses the original normals, with
    // integer bins covering the last row and column of odd-sized inputs.
    let pixels = src.as_chunks::<2>().0;
    let scale = |x: usize, a: usize, b: usize| (x as u64 * a as u64 / b as u64) as usize;
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.; 3];
            for v in scale(y, bh, h)..scale(y + 1, bh, h) {
                for u in scale(x, bw, w)..scale(x + 1, bw, w) {
                    let value = normal(&pixels[v * bw + u]);
                    for c in 0..3 {
                        sum[c] += value[c];
                    }
                }
            }
            let n = normalize(sum);
            out.extend(n[..2].iter().map(|&c| ((c + 1.) * 127.5).round() as u8));
        }
    }
    out
}

fn measure(data: &[u8], w: u32, h: u32, fit: Bc45Fit) -> Result<(), Box<dyn Error>> {
    let settings = Settings::new(Format::Bc5, Effort::Quality).with_bc45_fit(fit);
    let image = ImageView::rg8(data, w, h, 2 * w as usize)?;
    let blocks = encode(image, &settings)?;
    let decoded = decode(&blocks, Format::Bc5, w, h)?;
    let (mut peak, mut sum, mut worst) = (0, 0., 0f64);
    for (a, b) in data
        .as_chunks::<2>()
        .0
        .iter()
        .zip(decoded.as_chunks::<2>().0)
    {
        peak = peak.max(a[0].abs_diff(b[0])).max(a[1].abs_diff(b[1]));
        let (p, q) = (normal(a), normal(b));
        let angle = (p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
            .clamp(-1., 1.)
            .acos()
            .to_degrees();
        sum += angle;
        worst = worst.max(angle);
    }
    println!(
        "{w},{h},{fit:?},{},{peak},{:.4},{worst:.4}",
        blocks.len(),
        sum / (f64::from(w) * f64::from(h))
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (data, bw, bh) = match args.as_slice() {
        [] => {
            let mut bytes = Vec::new();
            for y in 0..65 {
                for x in 0..97 {
                    let p = (x as f64 - 48.) * 0.19;
                    let q = (y as f64 - 32.) * 0.13;
                    let n = normalize([1.7 * p.sin() * q.cos(), 1.1 * p.cos() * q.sin(), 1.]);
                    bytes.extend(n[..2].iter().map(|&c| ((c + 1.) * 127.5).round() as u8));
                }
            }
            (bytes, 97, 65)
        }
        [file, w, h] => (
            std::fs::read(file)?,
            w.to_str().ok_or("invalid width")?.parse::<u32>()?,
            h.to_str().ok_or("invalid height")?.parse::<u32>()?,
        ),
        _ => return Err("usage: bc5_normals [normals.rg width height]".into()),
    };
    let stride = (bw as usize).checked_mul(2).ok_or("row overflow")?;
    ImageView::rg8(&data, bw, bh, stride)?;
    if data.len() != stride * bh as usize {
        return Err("expected exactly one packed RG8 image".into());
    }
    let (mut w, mut h) = (bw, bh);
    println!("width,height,fit,bytes,peak_byte,mean_degrees,worst_degrees");
    loop {
        let level = if (w, h) == (bw, bh) {
            data.clone()
        } else {
            mip(&data, (bw as usize, bh as usize), (w as usize, h as usize))
        };
        for fit in [Bc45Fit::SquaredError, Bc45Fit::PeakBounded] {
            measure(&level, w, h, fit)?;
        }
        if w == 1 && h == 1 {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalize_overlength_texels_and_keep_odd_borders() {
        let n = normal(&[255, 255]);
        assert_eq!(n[2], 0.);
        assert!((n[0].hypot(n[1]) - 1.).abs() < 1e-12);
        assert_eq!(normalize([0.; 3]), [0., 0., 1.]);
        let xy = [128, 128, 128, 128, 255, 128];
        assert!(mip(&xy, (3, 1), (1, 1))[0] > 160);
    }
}
