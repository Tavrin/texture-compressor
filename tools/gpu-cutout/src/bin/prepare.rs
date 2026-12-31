//! Produce identical-source mip chains for the GPU comparison.
use std::{env, fs, io, path::PathBuf};
use texture_compressor::{
    encode, refine_bc7_alpha_contours, refine_bc7_alpha_test, AlphaPolicy, Effort, Format,
    ImageView, Settings,
};
fn generated(plume: bool) -> Vec<u8> {
    let mut chain = Vec::with_capacity(1_398_100);
    for y in 0..512 {
        for x in 0..512 {
            let u = x as f32 - 256.;
            let v = y as f32 - 256.;
            let d = if plume {
                let dx = (u + 0.001 * v * v).abs();
                let width = 145. * (1. - (v / 262.).powi(2)).max(0.);
                let leaf = (v - 0.42 * dx).rem_euclid(18.) - 9.;
                (2. - dx).max((6. - leaf.abs() - 0.033 * dx).min(width - dx))
            } else {
                let wire = |a: f32| 1.65 - (a.rem_euclid(22.) - 11.).abs();
                wire(u + v * 0.48).max(wire(v - u * 0.58))
            };
            let alpha = ((d + 0.5) * 255.).clamp(0., 255.) as u8;
            chain.extend_from_slice(&[50 + (x % 65) as u8, 120 + (y % 100) as u8, 45, alpha]);
        }
    }
    let mut begin = 0;
    for level in 0..9 {
        let w = 512 >> level;
        for y in (0..w).step_by(2) {
            for x in (0..w).step_by(2) {
                for c in 0..4 {
                    let i = begin + 4 * (w * y + x) + c;
                    let sum = [i, i + 4, i + w * 4, i + w * 4 + 4]
                        .into_iter()
                        .map(|j| u16::from(chain[j]))
                        .sum::<u16>();
                    chain.push(((sum + 2) / 4) as u8);
                }
            }
        }
        begin += w * w * 4;
    }
    chain
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let dst = PathBuf::from(
        args.next()
            .ok_or("Usage: prepare NEW_DIRECTORY [CHAIN.rgba ...]")?,
    );
    fs::create_dir(&dst)?;
    for (i, input) in [None, None].into_iter().chain(args.map(Some)).enumerate() {
        let (name, rgba) = if let Some(file) = input {
            let mut reader = fs::File::open(&file)?;
            let mut bytes = Vec::new();
            io::Read::read_to_end(&mut io::Read::take(&mut reader, 1_398_101), &mut bytes)?;
            if bytes.len() != 1_398_100 {
                return Err("Expected ten 512 to 1 RGBA8 mip levels".into());
            }
            (format!("input{}", i - 2), bytes)
        } else {
            (
                if i == 0 { "plume" } else { "wire" }.to_owned(),
                generated(i == 0),
            )
        };
        println!("image,{name}");
        fs::write(dst.join(format!("{name}.rgba")), &rgba)?;
        for threshold in [96, 128, 160] {
            let settings = Settings::new(Format::Bc7, Effort::Quality)
                .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold });
            let mut output: [Vec<u8>; 3] = Default::default();
            let mut begin = 0;
            for level in 0..10 {
                let w = 512 >> level;
                let end = begin + 4 * w * w;
                let view = ImageView::rgba8(&rgba[begin..end], w as u32, w as u32, 4 * w)?;
                let initial = encode(view, &settings)?;
                let mut grid = initial.clone();
                let mut area = initial.clone();
                let a = refine_bc7_alpha_test(view, threshold, &mut grid)?;
                let b = refine_bc7_alpha_contours(view, threshold, &mut area)?;
                println!("blocks,{name},{threshold},{level},{a},{b}");
                for (out, blocks) in output.iter_mut().zip([initial, grid, area]) {
                    out.extend(blocks);
                }
                begin = end;
            }
            for (policy, data) in ["quality", "grid", "contour"].into_iter().zip(output) {
                fs::write(dst.join(format!("{name}.{threshold}.{policy}.bc7")), data)?;
            }
        }
    }
    Ok(())
}
