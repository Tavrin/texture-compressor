//! Decoders for whole images and single blocks.
//!
//! Palette rounding: BC1 to BC3 colours and BC4/BC5 values round the exact
//! interpolated value to the nearest 8-bit one. BC3 alpha uses `(x + 1) / 7` and
//! `(x + 1) / 5`, inside the tolerance Direct3D allows. BC6H and BC7 are exact.
use crate::bc7::tables::{ANCHOR2, ANCHOR3A, ANCHOR3B, PART2, PART3};
use crate::{bc6h, Error, Format};
use alloc::vec::Vec;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Block-compression format of data to decode.
///
/// Every [`Format`] converts into this type, so the decode functions accept
/// either. The extra variants can be read but not written by this crate, which
/// is why they are not part of [`Format`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeFormat {
    /// BC1 with its one-bit alpha, to RGBA8. Transparent texels are `[0; 4]`.
    Bc1,
    /// BC1 without alpha, to RGBA8. The texels [`DecodeFormat::Bc1`] makes
    /// transparent are opaque black, as in Vulkan's `BC1_RGB` formats.
    Bc1Opaque,
    /// BC2 (DXT2 and DXT3) with four-bit alpha, to RGBA8.
    Bc2,
    /// BC3 (DXT4 and DXT5), to RGBA8.
    Bc3,
    /// Unsigned BC4, to one byte per texel.
    Bc4,
    /// Signed BC4, to one byte per texel holding an `i8` from -127 to 127.
    Bc4Snorm,
    /// Unsigned BC5, to two bytes per texel.
    Bc5,
    /// Signed BC5, to two bytes per texel, each an `i8` from -127 to 127.
    Bc5Snorm,
    /// Unsigned BC6H, to three half floats per texel.
    Bc6hUf16,
    /// Signed BC6H, to three half floats per texel.
    Bc6hSf16,
    /// BC7, to RGBA8.
    Bc7,
}
impl From<Format> for DecodeFormat {
    fn from(format: Format) -> Self {
        match format {
            Format::Bc1 => Self::Bc1,
            Format::Bc3 => Self::Bc3,
            Format::Bc4 => Self::Bc4,
            Format::Bc5 => Self::Bc5,
            Format::Bc7 => Self::Bc7,
            Format::Bc6hUf16 => Self::Bc6hUf16,
            Format::Bc6hSf16 => Self::Bc6hSf16,
        }
    }
}
impl DecodeFormat {
    /// Bytes per 4x4 block: 8 or 16.
    pub fn block_size(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc1Opaque | Self::Bc4 | Self::Bc4Snorm => 8,
            Self::Bc2
            | Self::Bc3
            | Self::Bc5
            | Self::Bc5Snorm
            | Self::Bc6hUf16
            | Self::Bc6hSf16
            | Self::Bc7 => 16,
        }
    }
    /// Decoded samples per texel: 4 for RGBA8, 1 for BC4, 2 for BC5 and
    /// 3 for BC6H. A sample is a byte, or a `u16` for BC6H.
    pub fn channels(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc1Opaque | Self::Bc2 | Self::Bc3 | Self::Bc7 => 4,
            Self::Bc4 | Self::Bc4Snorm => 1,
            Self::Bc5 | Self::Bc5Snorm => 2,
            Self::Bc6hUf16 | Self::Bc6hSf16 => 3,
        }
    }
    /// Input bytes needed for the dimensions, as [`encoded_len`](crate::encoded_len).
    pub fn encoded_len(self, width: u32, height: u32) -> Result<usize, Error> {
        crate::blocks_len(self.block_size(), width, height)
    }
    /// Samples in a decoded image without row padding.
    ///
    /// Returns [`Error::EmptyImage`] for zero dimensions or [`Error::Overflow`]
    /// if the count exceeds the supported address range.
    pub fn decoded_len(self, width: u32, height: u32) -> Result<usize, Error> {
        self.extent(width, height, self.row_len(width)?)
    }
    fn row_len(self, width: u32) -> Result<usize, Error> {
        (width as usize)
            .checked_mul(self.channels())
            .ok_or(Error::Overflow)
    }
    fn extent(self, width: u32, height: u32, stride: usize) -> Result<usize, Error> {
        if width == 0 || height == 0 {
            return Err(Error::EmptyImage);
        }
        let row = self.row_len(width)?;
        if stride < row {
            return Err(Error::InvalidStride);
        }
        (height as usize - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(row))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Error::Overflow)
    }
    fn is_hdr(self) -> bool {
        matches!(self, Self::Bc6hUf16 | Self::Bc6hSf16)
    }
}

/// Decode blocks in row order into a new image without row padding.
///
/// The output has [`DecodeFormat::channels`] bytes per texel. Bytes after the
/// last block are ignored. Returns [`Error::UnsupportedFormat`] for BC6H, which
/// needs [`decode_hdr`], [`Error::ShortInput`] for truncated data,
/// [`Error::EmptyImage`], [`Error::Overflow`] or [`Error::AllocationFailed`].
/// Input length is checked before the output is allocated.
///
/// ```
/// use texture_compressor::{decode, DecodeFormat};
/// // Two solid red 4x4 blocks hold a 6x3 image.
/// let blocks = [0x00, 0xf8, 0, 0, 0, 0, 0, 0].repeat(2);
/// let rgba = decode(&blocks, DecodeFormat::Bc1, 6, 3)?;
/// assert_eq!(rgba, [255, 0, 0, 255].repeat(6 * 3));
/// # Ok::<(), texture_compressor::Error>(())
/// ```
pub fn decode(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Error> {
    allocate(blocks, format.into(), width, height, |job, out| {
        decode_bytes(job, out, false)
    })
}
/// Decode into a caller-provided buffer whose rows start `stride` bytes apart.
///
/// Bytes between rows and after the last row are left untouched, and padding
/// after the last row is not required. Returns the errors of [`decode`], and
/// [`Error::InvalidStride`] or [`Error::ShortOutput`] if the image does not fit.
/// Nothing is written when an error is returned.
pub fn decode_into(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
    out: &mut [u8],
    stride: usize,
) -> Result<(), Error> {
    let job = Job::new(blocks, format.into(), width, height, stride)?;
    decode_bytes(job, out, false)
}
/// [`decode`] on the current Rayon pool, with the same output and errors.
///
/// Requires the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn decode_parallel(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Error> {
    allocate(blocks, format.into(), width, height, |job, out| {
        decode_bytes(job, out, true)
    })
}
/// [`decode_into`] on the current Rayon pool, with the same output and errors.
///
/// Requires the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn decode_into_parallel(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
    out: &mut [u8],
    stride: usize,
) -> Result<(), Error> {
    let job = Job::new(blocks, format.into(), width, height, stride)?;
    decode_bytes(job, out, true)
}
/// Decode BC6H blocks into a new RGB image of IEEE binary16 bit patterns.
///
/// The output has three `u16` per texel and no row padding. Returns
/// [`Error::UnsupportedFormat`] for other formats, which need [`decode`], and
/// otherwise the errors of [`decode`]. Reserved modes decode to zero.
pub fn decode_hdr(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
) -> Result<Vec<u16>, Error> {
    allocate(blocks, format.into(), width, height, |job, out| {
        decode_halves(job, out, false)
    })
}
/// Decode BC6H into a caller-provided buffer whose rows start `stride`
/// `u16` values apart.
///
/// Padding and errors are handled as in [`decode_into`].
pub fn decode_hdr_into(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
    out: &mut [u16],
    stride: usize,
) -> Result<(), Error> {
    let job = Job::new(blocks, format.into(), width, height, stride)?;
    decode_halves(job, out, false)
}
/// [`decode_hdr`] on the current Rayon pool, with the same output and errors.
///
/// Requires the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn decode_hdr_parallel(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
) -> Result<Vec<u16>, Error> {
    allocate(blocks, format.into(), width, height, |job, out| {
        decode_halves(job, out, true)
    })
}
/// [`decode_hdr_into`] on the current Rayon pool, with the same output and errors.
///
/// Requires the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn decode_hdr_into_parallel(
    blocks: &[u8],
    format: impl Into<DecodeFormat>,
    width: u32,
    height: u32,
    out: &mut [u16],
    stride: usize,
) -> Result<(), Error> {
    let job = Job::new(blocks, format.into(), width, height, stride)?;
    decode_halves(job, out, true)
}

/// Decode one BC1 block to RGBA8 texels in row order. Transparent texels are `[0; 4]`.
pub fn decode_bc1(block: &[u8; 8]) -> [[u8; 4]; 16] {
    core::array::from_fn(bc1(block, 0))
}
/// Decode one BC1 block that has no alpha: the texels [`decode_bc1`] makes
/// transparent are opaque black.
pub fn decode_bc1_opaque(block: &[u8; 8]) -> [[u8; 4]; 16] {
    core::array::from_fn(bc1(block, 255))
}
/// Decode one BC2 block to RGBA8 texels in row order.
pub fn decode_bc2(block: &[u8; 16]) -> [[u8; 4]; 16] {
    core::array::from_fn(bc2(block))
}
/// Decode one BC3 block to RGBA8 texels in row order.
pub fn decode_bc3(block: &[u8; 16]) -> [[u8; 4]; 16] {
    core::array::from_fn(bc3(block))
}
/// Decode one unsigned BC4 block to its texels in row order.
pub fn decode_bc4(block: &[u8; 8]) -> [u8; 16] {
    core::array::from_fn(red(block))
}
/// Decode one signed BC4 block to its texels in row order, from -127 to 127.
pub fn decode_bc4_snorm(block: &[u8; 8]) -> [i8; 16] {
    let red = signed_red(block);
    core::array::from_fn(|i| red(i).cast_signed())
}
/// Decode one unsigned BC5 block to its red and green texels in row order.
pub fn decode_bc5(block: &[u8; 16]) -> [[u8; 2]; 16] {
    core::array::from_fn(bc5(block))
}
/// Decode one signed BC5 block to its red and green texels in row order.
pub fn decode_bc5_snorm(block: &[u8; 16]) -> [[i8; 2]; 16] {
    let texel = signed_bc5(block);
    core::array::from_fn(|i| texel(i).map(u8::cast_signed))
}
/// Decode one BC7 block to RGBA8 texels in row order. The reserved mode, a
/// zero first byte, gives transparent black.
pub fn decode_bc7(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let bits = u128::from_le_bytes(*block);
    match block[0].trailing_zeros() {
        0 => bc7::<0>(bits),
        1 => bc7::<1>(bits),
        2 => bc7::<2>(bits),
        3 => bc7::<3>(bits),
        4 => bc7::<4>(bits),
        5 => bc7::<5>(bits),
        6 => bc7::<6>(bits),
        7 => bc7::<7>(bits),
        _ => [[0; 4]; 16],
    }
}

/// Validated input and geometry; `blocks` holds exactly the image's blocks.
#[derive(Clone, Copy)]
struct Job<'a> {
    blocks: &'a [u8],
    format: DecodeFormat,
    width: usize,
    stride: usize,
    extent: usize,
}
impl<'a> Job<'a> {
    fn new(
        blocks: &'a [u8],
        format: DecodeFormat,
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<Self, Error> {
        let extent = format.extent(width, height, stride)?;
        let len = format.encoded_len(width, height)?;
        Ok(Self {
            blocks: blocks.get(..len).ok_or(Error::ShortInput)?,
            format,
            width: width as usize,
            stride,
            extent,
        })
    }
}
fn allocate<T: Clone + Default>(
    blocks: &[u8],
    format: DecodeFormat,
    width: u32,
    height: u32,
    decode: impl FnOnce(Job<'_>, &mut [T]) -> Result<(), Error>,
) -> Result<Vec<T>, Error> {
    let job = Job::new(blocks, format, width, height, format.row_len(width)?)?;
    let mut out = Vec::new();
    // Refuse a wrong format before reserving memory for it.
    if format.is_hdr() == (size_of::<T>() == 1) {
        return Err(Error::UnsupportedFormat);
    }
    out.try_reserve_exact(job.extent)
        .map_err(|_| Error::AllocationFailed)?;
    out.resize(job.extent, T::default());
    decode(job, &mut out)?;
    Ok(out)
}
fn decode_bytes(job: Job<'_>, out: &mut [u8], parallel: bool) -> Result<(), Error> {
    match job.format {
        DecodeFormat::Bc1 => run(job, out, parallel, |b| bc1(b, 0)),
        DecodeFormat::Bc1Opaque => run(job, out, parallel, |b| bc1(b, 255)),
        DecodeFormat::Bc2 => run(job, out, parallel, bc2),
        DecodeFormat::Bc3 => run(job, out, parallel, bc3),
        DecodeFormat::Bc4 => run(job, out, parallel, |b| {
            let red = red(b);
            move |i| [red(i)]
        }),
        DecodeFormat::Bc4Snorm => run(job, out, parallel, |b| {
            let red = signed_red(b);
            move |i| [red(i)]
        }),
        DecodeFormat::Bc5 => run(job, out, parallel, bc5),
        DecodeFormat::Bc5Snorm => run(job, out, parallel, signed_bc5),
        DecodeFormat::Bc7 => run(job, out, parallel, |b| {
            let texels = decode_bc7(b);
            move |i| texels[i & 15]
        }),
        DecodeFormat::Bc6hUf16 | DecodeFormat::Bc6hSf16 => Err(Error::UnsupportedFormat),
    }
}
fn decode_halves(job: Job<'_>, out: &mut [u16], parallel: bool) -> Result<(), Error> {
    match job.format {
        DecodeFormat::Bc6hUf16 => run(job, out, parallel, bc6h::texels::<false>),
        DecodeFormat::Bc6hSf16 => run(job, out, parallel, bc6h::texels::<true>),
        _ => Err(Error::UnsupportedFormat),
    }
}
/// Decode every block row, each into its own band of up to four texel rows.
///
/// `decode` returns the texels of a block by index, so they are written straight
/// to the image and not through a temporary block.
fn run<const N: usize, const C: usize, T: Copy + Send, B: Fn(usize) -> [T; C]>(
    job: Job<'_>,
    out: &mut [T],
    parallel: bool,
    decode: impl Fn(&[u8; N]) -> B + Sync,
) -> Result<(), Error> {
    let out = out.get_mut(..job.extent).ok_or(Error::ShortOutput)?;
    let row = job.width.div_ceil(4) * N;
    let band = job.stride.saturating_mul(4);
    #[cfg(feature = "parallel")]
    if parallel {
        job.blocks
            .par_chunks(row)
            .zip(out.par_chunks_mut(band))
            .for_each(|(blocks, band)| decode_band(blocks, band, job.width, job.stride, &decode));
        return Ok(());
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    for (blocks, band) in job.blocks.chunks(row).zip(out.chunks_mut(band)) {
        decode_band(blocks, band, job.width, job.stride, &decode);
    }
    Ok(())
}
fn decode_band<const N: usize, const C: usize, T: Copy, B: Fn(usize) -> [T; C]>(
    blocks: &[u8],
    band: &mut [T],
    width: usize,
    stride: usize,
    decode: &impl Fn(&[u8; N]) -> B,
) {
    let blocks = blocks.as_chunks::<N>().0;
    // Rows below the image stay empty, so nothing is written for them.
    let mut rows: [&mut [[T; C]]; 4] = Default::default();
    for (row, texels) in rows.iter_mut().zip(band.chunks_mut(stride)) {
        *row = &mut texels.as_chunks_mut::<C>().0[..width];
    }
    let mut complete = 0;
    if !rows[3].is_empty() {
        complete = width / 4;
        let [a, b, c, d] = rows.each_mut().map(|row| row.as_chunks_mut::<4>().0);
        for ((((block, a), b), c), d) in blocks.iter().zip(a).zip(b).zip(c).zip(d) {
            let texel = decode(block);
            *a = core::array::from_fn(&texel);
            *b = core::array::from_fn(|x| texel(4 + x));
            *c = core::array::from_fn(|x| texel(8 + x));
            *d = core::array::from_fn(|x| texel(12 + x));
        }
    }
    for (bx, block) in blocks.iter().enumerate().skip(complete) {
        let texel = decode(block);
        for (y, row) in rows.iter_mut().enumerate() {
            for (x, out) in row.iter_mut().skip(bx * 4).take(4).enumerate() {
                *out = texel(4 * y + x);
            }
        }
    }
}

fn halves(block: &[u8; 16]) -> ([u8; 8], [u8; 8]) {
    let bits = u128::from_le_bytes(*block);
    (
        (bits as u64).to_le_bytes(),
        ((bits >> 64) as u64).to_le_bytes(),
    )
}
fn bc1(block: &[u8; 8], alpha: u8) -> impl Fn(usize) -> [u8; 4] {
    let (palette, indices) = (colours::<false>(block, alpha), indices(block));
    move |i| pick(&palette, indices, i)
}
fn bc2(block: &[u8; 16]) -> impl Fn(usize) -> [u8; 4] {
    let (alpha, colour) = halves(block);
    let (palette, indices) = (colours::<true>(&colour, 255), indices(&colour));
    let alpha = u64::from_le_bytes(alpha);
    move |i| {
        let [r, g, b, _] = pick(&palette, indices, i);
        [r, g, b, (alpha >> (4 * i) & 15) as u8 * 17]
    }
}
fn bc3(block: &[u8; 16]) -> impl Fn(usize) -> [u8; 4] {
    let (alpha, colour) = halves(block);
    let (palette, indices) = (colours::<true>(&colour, 255), indices(&colour));
    let alpha = ramp(&alpha, [1, 1]);
    move |i| {
        let [r, g, b, _] = pick(&palette, indices, i);
        [r, g, b, alpha(i)]
    }
}
fn red(block: &[u8; 8]) -> impl Fn(usize) -> u8 {
    ramp(block, [3, 2])
}
fn bc5(block: &[u8; 16]) -> impl Fn(usize) -> [u8; 2] {
    let (r, g) = halves(block);
    let (r, g) = (red(&r), red(&g));
    move |i| [r(i), g(i)]
}
fn signed_bc5(block: &[u8; 16]) -> impl Fn(usize) -> [u8; 2] {
    let (r, g) = halves(block);
    let (r, g) = (signed_red(&r), signed_red(&g));
    move |i| [r(i), g(i)]
}
fn indices(block: &[u8; 8]) -> u32 {
    (u64::from_le_bytes(*block) >> 32) as u32
}
fn pick(palette: &[u32; 4], indices: u32, i: usize) -> [u8; 4] {
    palette[(indices >> (2 * i) & 3) as usize].to_le_bytes()
}
/// The four palette colours as little-endian RGBA8. `FOUR` ignores endpoint
/// order, as BC2 and BC3 do; `alpha` belongs to the black fourth entry.
fn colours<const FOUR: bool>(block: &[u8; 8], alpha: u8) -> [u32; 4] {
    let bits = u64::from_le_bytes(*block) as u32;
    let (c0, c1) = (bits & 0xffff, bits >> 16);
    let split = |c: u32| (c >> 11, c >> 5 & 63, c & 31);
    let pack = |(r, g, b): (u32, u32, u32)| r | g << 8 | b << 16 | 0xff00_0000;
    let ((r0, g0, b0), (r1, g1, b1)) = (split(c0), split(c1));
    let end = |c: u32| {
        let (r, g, b) = split(c);
        pack((
            (r * 527 + 23) >> 6,
            (g * 259 + 33) >> 6,
            (b * 527 + 23) >> 6,
        ))
    };
    // Each constant pair here and above is the exact rounded division, for example of
    // (2 * r0 + r1) * 255 by 93; `palettes_round_to_nearest` checks them all.
    if FOUR || c0 > c1 {
        let third = |r, g, b| {
            pack((
                (r * 351 + 61) >> 7,
                (g * 2763 + 1039) >> 11,
                (b * 351 + 61) >> 7,
            ))
        };
        [
            end(c0),
            end(c1),
            third(2 * r0 + r1, 2 * g0 + g1, 2 * b0 + b1),
            third(r0 + 2 * r1, g0 + 2 * g1, b0 + 2 * b1),
        ]
    } else {
        let half = pack((
            ((r0 + r1) * 1053 + 125) >> 8,
            ((g0 + g1) * 4145 + 1019) >> 11,
            ((b0 + b1) * 1053 + 125) >> 8,
        ));
        [end(c0), end(c1), half, u32::from(alpha) << 24]
    }
}
/// Texels of an unsigned BC4 block, or of a BC3 alpha block, which differ in
/// the `bias` added before the divisions by 7 and 5.
fn ramp(block: &[u8; 8], bias: [u32; 2]) -> impl Fn(usize) -> u8 {
    let [a, b, ..] = *block;
    lookup(block, interpolate(a, b, a > b, bias, 0))
}
/// Texels of a signed BC4 block, as the bytes of an `i8`.
fn signed_red(block: &[u8; 8]) -> impl Fn(usize) -> u8 {
    // Work on value + 128. Direct3D compares the stored bytes; -128 only then
    // becomes -127.
    let (a, b) = (block[0] ^ 128, block[1] ^ 128);
    let palette = interpolate(a.max(1), b.max(1), a > b, [3, 2], 1);
    lookup(block, palette.map(|v| v ^ 128))
}
fn lookup(block: &[u8; 8], palette: [u8; 8]) -> impl Fn(usize) -> u8 {
    let codes = u64::from_le_bytes(*block) >> 16;
    move |i| palette[(codes >> (3 * i) & 7) as usize]
}
/// Palette of eight interpolated values, or of six followed by `low` and 255.
/// Without a branch, because the order of the endpoints is hard to predict.
fn interpolate(a: u8, b: u8, eight: bool, bias: [u32; 2], low: u8) -> [u8; 8] {
    // 65536 / 7 and 65536 / 5, rounded up: exact for dividends below 13107.
    let (steps, bias, divide) = if eight {
        (7, bias[0], 9363)
    } else {
        (5, bias[1], 13108)
    };
    let (wide_a, wide_b) = (u32::from(a), u32::from(b));
    let first = (wide_a * steps + bias) * divide;
    // The step can be negative, so the sum wraps on the way to a valid value.
    let step = wide_b.wrapping_sub(wide_a).wrapping_mul(divide);
    let value = |i: u32| (first.wrapping_add(step.wrapping_mul(i)) >> 16) as u8;
    let (sixth, seventh) = (value(5), value(6));
    [
        a,
        b,
        value(1),
        value(2),
        value(3),
        value(4),
        if eight { sixth } else { low },
        if eight { seventh } else { 255 },
    ]
}

/// Give an anchor index its implied zero top bit, which sits at bit `at`.
pub(crate) fn insert_zero(bits: u64, at: usize) -> u64 {
    let low = bits & ((1 << at) - 1);
    low | (bits ^ low) << 1
}
pub(super) const fn weights(bits: usize) -> [u16; 16] {
    match bits {
        2 => [0, 21, 43, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        3 => [0, 9, 18, 27, 37, 46, 55, 64, 0, 0, 0, 0, 0, 0, 0, 0],
        _ => [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64],
    }
}
/// Palette of one endpoint pair as little-endian RGBA8.
fn ramp7(palette: &mut [u32], ends: &[[u16; 4]; 2], bits: usize) {
    let [a, b] = ends;
    for (out, w) in palette.iter_mut().zip(weights(bits)).take(1 << bits) {
        *out = u32::from_le_bytes(core::array::from_fn(|c| {
            (((64 - w) * a[c] + w * b[c] + 32) >> 6) as u8
        }));
    }
}
/// Decode one mode. Every table lookup and field width below is a constant
/// for a given `MODE`, so each instance compiles to straight shifts.
fn bc7<const MODE: usize>(bits: u128) -> [[u8; 4]; 16] {
    let subsets = [3, 2, 3, 2, 1, 1, 1, 2][MODE];
    let partition_bits = [4, 6, 6, 6, 0, 0, 0, 6][MODE];
    let colour_bits = [4, 6, 5, 7, 5, 7, 7, 5][MODE];
    let alpha_bits = [0, 0, 0, 0, 6, 8, 7, 5][MODE];
    let index_bits = [3, 3, 2, 2, 2, 2, 4, 2][MODE];
    let second_bits = [0, 0, 0, 0, 3, 2, 0, 0][MODE];
    let p_bit = usize::from(matches!(MODE, 0 | 1 | 3 | 6 | 7));
    let mut pos = MODE + 1;
    let mut read = |n: usize| {
        let value = (bits >> pos) as u16 & ((1u16 << n) - 1);
        pos += n;
        value
    };
    let partition = usize::from(read(partition_bits)) & 63;
    let rotation = if second_bits > 0 { read(2) } else { 0 };
    let swapped = MODE == 4 && read(1) == 1;

    let mut ends = [[0u16; 4]; 6];
    let ends = &mut ends[..2 * subsets];
    for c in 0..3 {
        for end in ends.iter_mut() {
            end[c] = read(colour_bits);
        }
    }
    if alpha_bits > 0 {
        for end in ends.iter_mut() {
            end[3] = read(alpha_bits);
        }
    }
    if p_bit > 0 {
        let mut p = 0;
        for (i, end) in ends.iter_mut().enumerate() {
            // Mode 1 shares one bit between the two ends of a subset.
            if MODE != 1 || i % 2 == 0 {
                p = read(1);
            }
            *end = end.map(|v| v << 1 | p);
        }
    }
    let expand = |v: u16, n: usize| (v << (8 - n)) | (v >> (2 * n - 8));
    for end in ends.iter_mut() {
        let [r, g, b, a] = *end;
        let colour = colour_bits + p_bit;
        *end = [
            expand(r, colour),
            expand(g, colour),
            expand(b, colour),
            if alpha_bits > 0 {
                expand(a, alpha_bits + p_bit)
            } else {
                255
            },
        ];
    }

    let mut indices = (bits >> pos) as u64;
    if second_bits > 0 {
        // Two index sets, one subset. Swapping the endpoint channels up front
        // applies the rotation; one channel then follows its own index set.
        let single = if rotation > 0 {
            for end in ends.iter_mut() {
                end.swap(3, usize::from(rotation - 1));
            }
            rotation - 1
        } else {
            3
        };
        let mut second = (bits >> (pos + 16 * index_bits - 1)) as u64;
        indices = insert_zero(indices, index_bits - 1);
        second = insert_zero(second, second_bits - 1);
        let (mut palette, mut other) = ([0; 8], [0; 8]);
        for ends in ends.as_chunks::<2>().0 {
            ramp7(&mut palette, ends, index_bits);
            ramp7(&mut other, ends, second_bits);
        }
        let mut mask = 255u32 << (8 * single);
        if swapped {
            mask = !mask;
        }
        return core::array::from_fn(|i| {
            let first = palette[(indices >> (index_bits * i)) as usize & ((1 << index_bits) - 1)];
            let second = other[(second >> (second_bits * i)) as usize & ((1 << second_bits) - 1)];
            (first & !mask | second & mask).to_le_bytes()
        });
    }

    let mut palette = [0; 32];
    for (palette, ends) in palette
        .chunks_exact_mut(1 << index_bits)
        .zip(ends.as_chunks::<2>().0)
    {
        ramp7(palette, ends, index_bits);
    }
    // Anchors go in ascending order: each insertion moves the later ones up.
    let top = |i: usize| i * index_bits + index_bits - 1;
    indices = insert_zero(indices, top(0));
    let pattern = match subsets {
        2 => {
            indices = insert_zero(indices, top(ANCHOR2[partition]));
            PART2[partition]
        }
        3 => {
            let (a, b) = (ANCHOR3A[partition], ANCHOR3B[partition]);
            indices = insert_zero(indices, top(a.min(b)));
            indices = insert_zero(indices, top(a.max(b)));
            PART3[partition]
        }
        _ => 0,
    };
    core::array::from_fn(|i| {
        let subset = (pattern >> (2 * i) & 3) as usize;
        let index = (indices >> (index_bits * i)) as usize & ((1 << index_bits) - 1);
        palette[(subset << index_bits | index) & 31].to_le_bytes()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nearest(numerator: u32, denominator: u32) -> u8 {
        ((2 * numerator + denominator) / (2 * denominator)) as u8
    }

    #[test]
    fn palettes_round_to_nearest() {
        for a in 0..64u32 {
            for b in 0..64u32 {
                let (r0, r1) = (a & 31, b & 31);
                let (c0, c1) = (r0 << 11 | a << 5 | r0, r1 << 11 | b << 5 | r1);
                let block = u64::from(c0 | c1 << 16).to_le_bytes();
                let check = |colour: u32, x: u32, y: u32, n: u32| {
                    let red = nearest((x * r0 + y * r1) * 255, 31 * n);
                    let green = nearest((x * a + y * b) * 255, 63 * n);
                    assert_eq!(colour.to_le_bytes(), [red, green, red, 255], "{a} {b}");
                };
                let four = colours::<true>(&block, 0);
                for (colour, (x, y)) in four.into_iter().zip([(3, 0), (0, 3), (2, 1), (1, 2)]) {
                    check(colour, x, y, 3);
                }
                if c0 <= c1 {
                    check(colours::<false>(&block, 0)[2], 1, 1, 2);
                }
            }
        }
    }

    #[test]
    fn signed_minus_128_compares_as_stored() {
        // Direct3D selects the eight-value palette here, so no code gives +1.
        let block = [0x81, 0x80, 255, 255, 255, 255, 255, 255];
        assert_eq!(decode_bc4_snorm(&block), [-127; 16]);
        // Equal stored bytes select the palette whose last code is +1.
        let block = [0x80, 0x80, 255, 255, 255, 255, 255, 255];
        assert_eq!(decode_bc4_snorm(&block), [127; 16]);
    }
}
