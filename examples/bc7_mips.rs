//! Compare prefiltered mip coverage and BC7 cutoff changes before sampling.
//! Run with `cargo run --release --example bc7_mips`.
mod foliage;

use foliage::{base, box_filter, decoded_counts, CUTOFF};
use texture_compressor::{encode, AlphaCoverage, AlphaPolicy, Effort, Format, ImageView, Settings};

const W: usize = 97;
const H: usize = 65;
fn passing(data: &[u8]) -> usize {
    data.as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] >= CUTOFF)
        .count()
}

fn measure(data: &[u8], w: usize, h: usize, policy: AlphaPolicy) -> (usize, usize) {
    let view = ImageView::rgba8(data, w as u32, h as u32, 4 * w).unwrap();
    let settings = Settings::new(Format::Bc7, Effort::Quality).with_alpha(policy);
    decoded_counts(&encode(view, &settings).unwrap(), data, w, h, policy)
}

fn main() {
    println!("BC7 Quality, alpha >= {CUTOFF}. Each pair is decoded passes / decision changes vs encoder input.");
    let pair = |(passed, changes): (usize, usize)| format!("{passed:4}/{changes:<4}");
    println!(
        "image  size  filtered   default    exact zero  exact test  target   adjusted + exact test"
    );
    for kind in ["fern", "grass"] {
        let base = base(kind, W, H);
        let view = ImageView::rgba8(&base, W as u32, H as u32, W * 4).unwrap();
        let coverage = AlphaCoverage::from_base(view, CUTOFF).unwrap();
        let (mut w, mut h) = (W, H);
        loop {
            let mut mip = box_filter(&base, (W, H), w, h);
            let filtered = passing(&mip);
            let ordinary = measure(&mip, w, h, AlphaPolicy::Opaque);
            let zeros = measure(&mip, w, h, AlphaPolicy::PreserveZeroAlpha);
            let exact = measure(&mip, w, h, coverage.policy());
            assert_eq!(exact, (filtered, 0));
            let target = coverage
                .adjust_mip(&mut mip, w as u32, h as u32, 4 * w)
                .unwrap();
            let adjusted = measure(&mip, w, h, coverage.policy());
            assert_eq!(adjusted, (target, 0));
            println!(
                "{kind:5} {w:2}x{h:<2} {filtered:8}   {}  {}  {}  {target:6}   {}",
                pair(ordinary),
                pair(zeros),
                pair(exact),
                pair(adjusted)
            );
            if w == 1 && h == 1 {
                break;
            }
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
    }
}
