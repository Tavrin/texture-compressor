//! Build a 2D BC7_UNORM DDS with straight alpha and the full mip chain.
//! Run with `cargo run --release --example bc7_dds -- output.dds [input.rgba width height]`.
//! Omit all arguments to check a generated fern in memory.
mod foliage;

use foliage::{base, box_filter, decoded_counts, CUTOFF};
use std::fs::File;
use std::io::{Read, Write};
use texture_compressor::{
    encode_into, encoded_len, AlphaCoverage, Effort, Error, Format, ImageView, Settings,
};

// The 4-byte signature, 124-byte DDS_HEADER and 20-byte DDS_HEADER_DXT10.
// https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dds-header
// https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dds-file-layout-for-textures
fn header(width: u32, height: u32, levels: u32, linear_size: u32) -> Vec<u8> {
    let mut words = [0u32; 37];
    words[0] = u32::from_le_bytes(*b"DDS ");
    words[1] = 124;
    words[2] = 0x1007 | 0x20000 | 0x80000; // texture, mip count, linear size
    words[3] = height;
    words[4] = width;
    words[5] = linear_size;
    words[7] = levels;
    words[19] = 32; // DDS_PIXELFORMAT
    words[20] = 4; // DDPF_FOURCC
    words[21] = u32::from_le_bytes(*b"DX10");
    words[27] = 0x1000 | 0x8 | 0x400000; // texture, complex, mipmap
    words[32] = 98; // DXGI_FORMAT_BC7_UNORM
    words[33] = 3; // D3D10_RESOURCE_DIMENSION_TEXTURE2D
    words[35] = 1; // one array slice
    words[36] = 1; // straight alpha
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn build_dds(rgba: &[u8], width: usize, height: usize) -> Result<Vec<u8>, Error> {
    let (w, h) = (width as u32, height as u32);
    let base = ImageView::rgba8(rgba, w, h, 4 * width)?;
    let coverage = AlphaCoverage::from_base(base, CUTOFF)?;
    let settings = Settings::new(Format::Bc7, Effort::Balanced).with_alpha(coverage.policy());
    let levels = w.max(h).ilog2() + 1;
    let mut dds = header(w, h, levels, encoded_len(Format::Bc7, w, h)? as u32);

    for level in 0..levels {
        let (w, h) = ((width >> level).max(1), (height >> level).max(1));
        let stride = 4 * w;
        // Always filter from the original. Keep the base unchanged.
        let mut mip;
        let data = if level == 0 {
            rgba
        } else {
            mip = box_filter(rgba, (width, height), w, h);
            coverage.adjust_mip(&mut mip, w as u32, h as u32, stride)?;
            &mip
        };
        let image = ImageView::rgba8(data, w as u32, h as u32, stride)?;
        let offset = dds.len();
        dds.resize(offset + encoded_len(Format::Bc7, w as u32, h as u32)?, 0);
        let blocks = &mut dds[offset..];
        encode_into(image, &settings, blocks)?;
        // Independently decode every visible texel, including partial blocks.
        let (_, changes) = decoded_counts(blocks, data, w, h, coverage.policy());
        assert_eq!(changes, 0, "cutoff changed at mip {level}");
    }
    Ok(dds)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (rgba, width, height) = match args.as_slice() {
        [] | [_] => (base("fern", 96, 64), 96, 64),
        [_, input, width, height] => {
            let w = width.to_string_lossy().parse::<usize>()?;
            let h = height.to_string_lossy().parse::<usize>()?;
            if [w, h]
                .iter()
                .any(|&n| !(4..=16384).contains(&n) || !n.is_multiple_of(4))
            {
                return Err("expected multiples of 4 from 4 through 16384".into());
            }
            let size = w * h * 4;
            let mut rgba = Vec::new();
            File::open(input)?
                .take(size as u64 + 1)
                .read_to_end(&mut rgba)?;
            if rgba.len() != size {
                return Err(format!("expected {size} tightly packed RGBA8 bytes").into());
            }
            (rgba, w, h)
        }
        _ => return Err("usage: bc7_dds [output.dds [input.rgba width height]]".into()),
    };
    let bytes = build_dds(&rgba, width, height).map_err(|e| e.to_string())?;
    if let Some(path) = args.first() {
        File::create_new(path)?.write_all(&bytes)?;
    }
    println!(
        "Checked {width}x{height} BC7_UNORM, {} mips, {} bytes",
        width.max(height).ilog2() + 1,
        bytes.len()
    );
    Ok(())
}

#[test]
fn dx10_header_and_partial_mips() {
    let dds = build_dds(&[255; 12 * 4 * 4], 12, 4).unwrap();
    let word = |offset: usize| u32::from_le_bytes(dds[offset..offset + 4].try_into().unwrap());
    assert_eq!(&dds[..4], b"DDS ");
    assert_eq!((word(4), word(8)), (124, 0xa1007));
    assert_eq!((word(12), word(16), word(20), word(28)), (4, 12, 48, 4));
    assert_eq!((word(76), word(80), word(108)), (32, 4, 0x401008));
    assert_eq!(&dds[84..88], b"DX10");
    assert_eq!(
        (word(128), word(132), word(136), word(140), word(144)),
        (98, 3, 0, 1, 1)
    );
    // 12x4, 6x2, 3x1, 1x1. Even the last two mips occupy a full block each.
    assert_eq!(dds.len(), 148 + 48 + 32 + 16 + 16);
}
