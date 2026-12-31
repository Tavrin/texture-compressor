# texture-compressor

Compress and decompress texture maps in Rust for a game asset pipeline, a
texture tool or a renderer. The encoder produces deterministic GPU blocks on
native targets and WebAssembly, and the decoder turns BC1 to BC7 blocks back
into pixels. Start with `Effort::Balanced` and choose a format for each map.

| Task | Rust entry point | Cargo feature |
| --- | --- | --- |
| [Base colour, sprites and decals](#rgba8-to-bc7) | `ImageView::rgba8` → `encode` with `Format::Bc7` or `Format::Bc3` | Default |
| [Opaque colour or one-bit cutouts](#choosing-an-alpha-policy) | `Format::Bc1`, optionally `AlphaPolicy::PunchThrough` | Default |
| [Roughness, metalness and masks](#single-channel-to-bc4) | `ImageView::r8` → `Format::Bc4` | Default |
| [Normal map XY](#normal-map-to-bc5) | `ImageView::rg8` → `Format::Bc5` | Default |
| [HDR environment maps](#hdr-rgb-to-bc6h) | `HdrImageView::rgb_f32` → `encode_hdr` with `Format::Bc6hUf16` | Default |
| [Turn blocks back into pixels](#decode-blocks-to-pixels) | `decode` or `decode_into`; `decode_hdr` for BC6H | Default |
| [Reuse an output buffer](#usage) | `encoded_len` and `encode_into` or `encode_hdr_into` | Default |
| [Encode byte images with Rayon](#cargo-features) | `encode_parallel` or `encode_into_parallel` | `parallel` |
| [Keep zero alpha exact in UI cutouts](#exact-transparent-texels-in-bc7) | `Format::Bc7` with `AlphaPolicy::PreserveZeroAlpha` | Default |
| [Apply a fixed alpha cutoff to foliage mips](#alpha-tested-bc7-mip-chains) | `AlphaCoverage` and BC7 `AlphaPolicy::PreserveAlphaTest` | Default |
| [Refine filtered alpha across blocks](#refining-bilinear-edges) | `refine_bc7_alpha_test`, `refine_bc7_alpha_contours` and [Cutout Lab](https://github.com/Tavrin/texture-compressor/blob/v0.2.7/examples/browser/README.md) | Default |
| [Export a cutout as DDS](#export-a-cutout-as-dds) | `bc7_dds` example with `encode_into` | Default |

## Install

Use Rust 1.98 or later. `PreserveZeroAlpha`, `PreserveAlphaTest` and
`AlphaCoverage` require version 0.2.5 or later. Image decoding is available
from 0.2.6 and BC7 bilinear refinement from 0.2.7.

```toml
[dependencies]
texture-compressor = "0.2.7"
```

To try this checkout from a neighbouring project, use
`texture-compressor = { path = "../texture-compressor" }` in its dependencies.

## Usage

Decode the source image and generate any mip levels in your application.
Encode each level separately. `ImageView` strides count bytes and
`HdrImageView` strides count samples. Partial 4×4 blocks repeat the nearest
edge texel.

`encode` returns raw blocks in row order. Pack them into a texture container
or copy them to your upload buffer using the required row pitch. To reuse
storage, size the buffer with
`encoded_len(format, width, height)?` and call
`encode_into(image, &settings, &mut buffer)?`.

### RGBA8 to BC7

```rust
use texture_compressor::{encode, Effort, Format, ImageView, Settings};

let rgba = [255u8; 4 * 4 * 4];
let image = ImageView::rgba8(&rgba, 4, 4, 16)?;
let blocks = encode(image, &Settings::new(Format::Bc7, Effort::Balanced))?;
assert_eq!(blocks.len(), 16);
# Ok::<(), texture_compressor::Error>(())
```

### Decode blocks to pixels

```rust
use texture_compressor::{decode, decode_into, DecodeFormat, Format};

let blocks = [0u8; 2 * 16]; // two BC3 blocks hold a 6x3 image
let rgba = decode(&blocks, Format::Bc3, 6, 3)?;
assert_eq!(rgba.len(), 6 * 3 * 4);

// BC2 can be read but not written. Rows start 32 bytes apart here.
let mut buffer = [0u8; 3 * 32];
decode_into(&blocks, DecodeFormat::Bc2, 6, 3, &mut buffer, 32)?;
# Ok::<(), texture_compressor::Error>(())
```

The decode functions take a `Format` or a `DecodeFormat`. `DecodeFormat` adds
the formats this crate reads but does not write, so they cannot be passed to
`encode`.

| `DecodeFormat` | Output | Samples per texel |
| --- | --- | ---: |
| `Bc1`, `Bc1Opaque`, `Bc2`, `Bc3`, `Bc7` | RGBA8 | 4 |
| `Bc4`, `Bc4Snorm` | red byte | 1 |
| `Bc5`, `Bc5Snorm` | red and green bytes | 2 |
| `Bc6hUf16`, `Bc6hSf16` with `decode_hdr` | RGB binary16 bits in `u16` | 3 |

- Data holds one image: call once per mip level, array layer or cube face.
  Sizes need not be multiples of four. Extra input is ignored, and truncated
  input returns `Error::ShortInput` before any allocation.
- Signed formats store each `i8` in a byte, from -127 to 127. Read them with
  `u8::cast_signed`.
- sRGB data stays sRGB. Premultiplied alpha (DXT2 and DXT4) stays premultiplied.
- `Bc1` makes the fourth colour of three-colour blocks transparent black.
  `Bc1Opaque` makes it opaque black, for data stored without alpha.
- BC6H and BC7 have one correct result, and reserved modes decode to zero.
  Direct3D leaves some rounding open for the others: colours, BC4 and BC5 round
  to the nearest 8-bit value, and BC3 alpha computes `(x + 1) / 7` or
  `(x + 1) / 5`. A GPU can differ by a small amount and filters BC4 and BC5 with
  more than 8 bits.
- `decode_bc1` to `decode_bc7` decode a single block.

The output equals `bcdec_rs` 0.2.1 on random and encoded blocks, except in two
cases. For signed BC4 and BC5 endpoints stored as -127 and -128, `bcdec_rs`
clamps before comparing them; this crate compares the stored values, as the
[Direct3D specification](https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm)
does (section 19.5.10). Khronos leaves that pair undefined. For signed BC6H,
values that scale to zero keep their sign, as in the Khronos specification.
Direct3D's sample code and `bcdec_rs` drop it.

Speed on one thread for a 2048x2048 picture, in million texels per second. These
are medians of nine alternating runs on a Ryzen 9 7945HX that was busy with other
work, so compare the two columns, not the absolute values. Reproduce with
`cargo run --release --example decode_measure`.

| Format | This crate | `bcdec_rs` 0.2.1 |
| --- | ---: | ---: |
| BC1 | 621 | 458 |
| BC2 | 359 | 256 |
| BC3 | 247 | 209 |
| BC4 unsigned / signed | 1181 / 1049 | 981 / 879 |
| BC5 unsigned / signed | 561 / 489 | 479 / 409 |
| BC6H unsigned / signed | 66 / 62 | 54 / 45 |
| BC7 opaque / with alpha | 172 / 222 | 87 / 99 |

### Choosing an alpha policy

`Settings::new` uses `AlphaPolicy::Opaque`. This makes BC1 opaque. BC3 and
BC7 still encode straight alpha and score RGB even where alpha is zero.
Keep this default when filtering can sample hidden colour.

- For one-bit BC1 cutouts, add
  `.with_alpha(AlphaPolicy::PunchThrough { threshold: 128 })`.
  Texels with alpha below 128 become transparent.
- For BC7 with premultiplied input or unfiltered cutouts, use
  `.with_alpha(AlphaPolicy::IgnoreTransparentColour)` when hidden RGB
  can be discarded. Balanced and Quality then skip that colour in the fit.
  Fast still scores every texel.

### Exact transparent texels in BC7

For UI cutouts and masks, opt in with `PreserveZeroAlpha`.
Every source texel with alpha zero decodes to alpha zero. Blocks with no such
texel produce the same bytes as the default. Other formats reject this
policy with `Error::UnsupportedPolicy`.

The decode check below uses `bcdec_rs = "0.2"` as a dev dependency.

```rust
use texture_compressor::{encode, AlphaPolicy, Effort, Format, ImageView, Settings};

let mut rgba = [255u8; 4 * 4 * 4];
rgba[3] = 0; // transparent white
rgba[7] = 128; // soft edge
let image = ImageView::rgba8(&rgba, 4, 4, 16)?;
let settings = Settings::new(Format::Bc7, Effort::Balanced)
    .with_alpha(AlphaPolicy::PreserveZeroAlpha);
let block = encode(image, &settings)?;
let mut decoded = [0; 64];
bcdec_rs::bc7(&block, &mut decoded, 16); // independent decoder, a dev dependency
assert_eq!(decoded[3], 0);
# Ok::<(), texture_compressor::Error>(())
```

This applies to individual decoded texels before filtering. Encode each mip
with this policy to protect the zeros in that mip. Downsampling can change
coverage, and filtered samples can mix in nonzero alpha. Nonzero alpha can
round to zero. Colour under transparency still counts in the fit, but all
colour and nonzero alpha remain lossy.

Fast fits mode 6 with a zero endpoint and modes 4/5 with separate alpha
selectors. Balanced and Quality first keep the ordinary result if it meets
the constraint. Otherwise they try those constrained fits with additional
refinement. The constraint can cost time or increase other channel errors.

Run `cargo run --release --example bc7_cutout` for a decoded comparison of
opaque, hard and soft diagonal edges at all three efforts. It reports changed
zero-alpha texels and cutoff decisions at 128, peak absolute byte errors,
root mean square errors including hidden RGB, and median serial throughput
over five encodes of each generated 64×64 image. Decoding and allocation
are outside the timed section.

For example, on the generated soft edge at Quality, the default changed
585 of 963 transparent texels. `PreserveZeroAlpha` changed none. Alpha
RMSE over all texels increased from 2.41 to 2.52 on a 0–255 scale in that
x86-64 run. Check the effect at your actual material cutoff too.

### Alpha-tested BC7 mip chains

For foliage and other cutouts rendered with a fixed
inclusive byte threshold, use `AlphaPolicy::PreserveAlphaTest { threshold: 128 }`. Every
texel passes `alpha >= 128` after BC7 decoding exactly when it passed before
encoding. Source zeros still decode to zero. This also works for a single
image and any other byte cutoff, including 1 and 255. A cutoff of zero
passes everything and gives the same bytes as `PreserveZeroAlpha`.

Filtering a mip can already change how many texels pass. To compensate,
measure the base once with `AlphaCoverage::from_base`, adjust each smaller
level before encoding and use the matching `policy()` for all levels.

```rust
use texture_compressor::{encode, AlphaCoverage, Effort, Format, ImageView, Settings};

// Three of eight base texels pass the cutoff.
let mut rgba = [255u8; 8 * 4];
rgba[3] = 253; // The rounded left box average is (253 + 255 + 0 + 0) / 4.
for p in rgba.chunks_exact_mut(4).skip(3) {
    p[3] = 0;
}
let base = ImageView::rgba8(&rgba, 4, 2, 16)?;
let coverage = AlphaCoverage::from_base(base, 128)?;
let settings = Settings::new(Format::Bc7, Effort::Balanced)
    .with_alpha(coverage.policy());
let base_blocks = encode(base, &settings)?;

// A 2x1 box-filtered mip. Both samples currently fail.
// The nearest representation of 3/8 here is one passing texel.
let mut mip = [255, 255, 255, 127, 255, 255, 255, 64];
assert_eq!(coverage.adjust_mip(&mut mip, 2, 1, 8)?, 1);
assert_eq!([mip[3], mip[7]], [128, 64]);
let mip_blocks = encode(ImageView::rgba8(&mip, 2, 1, 8)?, &settings)?;
# Ok::<(), texture_compressor::Error>(())
```

Generate each mip from the original or an unadjusted level. Use straight
RGBA8. The helper allocates no memory and leaves RGB and row padding alone.
It rounds the base fraction times the mip size to the nearest count (ties
up), capped at the available nonzero texels for positive thresholds.
It changes only the closest alphas that must cross, moving them to the
cutoff or one byte below it. Ties are spread evenly in row-major order.
Sparse features can vanish at low resolutions. The guarantee covers the
whole image's count and the adjusted texels' decoded decisions. Individual
shapes, other cutoffs and filtered GPU samples can still change.

Opaque blocks keep the ordinary BC7 bytes. Balanced keeps its ordinary
result when it satisfies the mask. For a nonzero threshold, Quality
also refines alpha endpoints in modes 4, 5 and 6 on blocks spanning
the cutoff. It can change a selector only when the decoded RGB stays
identical. This pass preserves the exact texel mask and rejects any
increase in the block's squared alpha error. It favours fits that
keep the cutoff in the same place between adjacent texels. The search
sees one block at one mip level.
Bilinear or trilinear sampling can still change more cutoff decisions
than the default on some textures. Check your material at its intended
viewing distances.

The constrained search can cost time or increase RGB and alpha errors
relative to the default policy. Other formats reject this policy.

Run `cargo run --release --example bc7_mips` for two generated cutouts,
including a sparse grass texture. It independently decodes every level
from 97×65 through 1×1 and reports both passing counts and changed decisions.

### Refining bilinear edges

After encoding a mip with `PreserveAlphaTest`, optionally run one of two
image-wide passes. Both inspect neighboring blocks when choosing alpha
endpoints. Ordinary encoding is unchanged.

```rust
use texture_compressor::{encode, refine_bc7_alpha_test, AlphaPolicy, Effort, Format, ImageView};
use texture_compressor::Settings;

# let pixels = [255; 32 * 32 * 4];
let image = ImageView::rgba8(&pixels, 32, 32, 32 * 4)?;
let config = Settings::new(Format::Bc7, Effort::Quality)
    .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold: 128 });
let mut blocks = encode(image, &config)?;
let changed = refine_bc7_alpha_test(image, 128, &mut blocks)?;
# Ok::<(), texture_compressor::Error>(())
```

With `refine_bc7_alpha_test`, each change reduces incorrect cutoff decisions on at least
one of two grids (4×4 and 8×8 sample centers per bilinear cell) and
increases neither count. It keeps decoded RGB, zero source alpha and
each texel's cutoff decision. Peak and total squared alpha error per
block cannot increase. The pass uses fixed stack space. It runs in row
order after either serial or parallel encoding.

For a moving camera, try `refine_bc7_alpha_contours(image, 128, &mut blocks)`
as an alternative. It estimates the area where the filtered cutouts
disagree. It integrates passing intervals along 16 horizontal and 16
vertical lines in each cell. It can correct edges even when both grids
already agree. Every accepted change lowers that estimate while preserving
both grid counts or improving them. The same per-block and texel checks
apply. This additional search can take longer. Both passes are optional.

Both passes use a byte cutoff of `threshold - 0.5`. They sample full
cells within the mip, including block boundaries. Wrap seams, other
sample positions, actual GPU precision and fractional mip levels can
give different results. [Run the Vulkan comparison](https://github.com/Tavrin/texture-compressor/blob/v0.2.7/tools/gpu-cutout/README.md)
to check your own mip chains alongside two generated masks. It counts
both corrected and newly introduced errors across eight sampling cases.

Run `cargo run --release --example bc7_filtered`, or append
`-- image.rgba width height` for a packed, straight-alpha RGBA8 file.
The output compares both passes on the fitted grids and independent 5×5 and 7×7 grids. For visual inspection, build
[Cutout Lab](https://github.com/Tavrin/texture-compressor/blob/v0.2.7/examples/browser/README.md) from the source repository and
open the resulting HTML locally.

### Export a cutout as DDS

Run the example from the crate directory. The first command creates a 96×64
fern. The second reads your own tightly packed, linear RGBA8 file with
straight alpha. Both create a new file and refuse to overwrite it.

```sh
cargo run --release --example bc7_dds -- fern.dds
cargo run --release --example bc7_dds -- leaves.dds leaves.rgba 1024 512
```

The example accepts top-level dimensions that are multiples of four from
4 through 16384. It box-filters each level from the source, adjusts coverage
at 128 and calls `encode_into` for every level through 1×1. It independently
decodes the blocks to check each texel's cutoff decision and zero alpha
before writing a 2D BC7_UNORM DDS with a DX10 header. The box filter averages
each channel separately. For assets that need colour dilation or an sRGB
conversion, perform those steps in your pipeline.

### Single channel to BC4

```rust
use texture_compressor::{encode, Effort, Format, ImageView, Settings};

let roughness = [128u8; 4 * 4];
let image = ImageView::r8(&roughness, 4, 4, 4)?;
let blocks = encode(image, &Settings::new(Format::Bc4, Effort::Balanced))?;
assert_eq!(blocks.len(), 8);
# Ok::<(), texture_compressor::Error>(())
```

### Normal map to BC5

Store the normal's X and Y components as unsigned R and G bytes. Reconstruct Z
when sampling the texture. Prepare the XY values before encoding.

```rust
use texture_compressor::{encode, Effort, Format, ImageView, Settings};

let normal_xy = [128u8; 4 * 4 * 2];
let image = ImageView::rg8(&normal_xy, 4, 4, 8)?;
let blocks = encode(image, &Settings::new(Format::Bc5, Effort::Balanced))?;
assert_eq!(blocks.len(), 16);
# Ok::<(), texture_compressor::Error>(())
```

Run `cargo run --release --example bc5_normals` to compare peak byte
error and mean and worst angular error for both fits at each mip. Pass
`-- normals.rg width height` to use your own tightly packed linear RG8
image with positive Z. The example reconstructs normals before filtering,
renormalizes the mip averages, encodes the resulting XY values and measures
the directions reconstructed from decoded BC5.

### Bound BC4/BC5 peak byte error

For masks and normal maps, opt in with `Bc45Fit::PeakBounded`.

```rust
use texture_compressor::{encode, Bc45Fit, Effort, Format, ImageView, Settings};

let xy = [128u8; 4 * 4 * 2];
let settings = Settings::new(Format::Bc5, Effort::Balanced).with_bc45_fit(Bc45Fit::PeakBounded);
let blocks = encode(ImageView::rg8(&xy, 4, 4, 8)?, &settings)?;
# Ok::<(), texture_compressor::Error>(())
```

For each channel and block, this starts with maximum/minimum endpoints and
nearest palette selectors. Fast and Balanced keep these endpoints and need no
search or normal-angle guard. Quality searches for lower squared error without
increasing that fit's maximum absolute byte error, using the preset's fit and a
fixed endpoint neighborhood. The bound refers to the
unsigned integer BC4 reconstruction, including replicated edge texels.
The range fit supplies the reference for this bound. BC5 also rejects a
refinement if its worst reconstructed positive-Z normal angle increases
relative to that range fit, using an integer score with twelve fractional
coordinate bits. XY outside the unit disk uses
Z = 0 and normalized vectors. This does not bound mean angular error or promise
angular quality against every other encoder. Quality trades extra encoding work
for lower squared error within the byte-error and normal-angle bounds.
BC4 and BC5 support it at every preset. BC1, BC3 and BC7 ignore it.

`Settings::new` keeps `Bc45Fit::SquaredError`, preserving existing preset output.
Build the `#[non_exhaustive]` settings with `Settings::new` plus
`with_alpha` and `with_bc45_fit`. `Format`, `Effort`, `AlphaPolicy`, `Bc45Fit`
and `Error` are also `#[non_exhaustive]`, so matches on them need a wildcard arm.

## Cargo features

- Defaults are `std` and `simd`. With `std`, x86 dispatch checks SSE4.1 and
  AVX2 at runtime. Without `std`, dispatch uses compile-time target features.
  NEON on AArch64 and simd128 on WebAssembly also require compile-time support.
  Unsupported targets use scalar encoding. The
  [SIMD safety notes](src/bc7_simd/SAFETY.md) cover the private unsafe code.
- For scalar `no_std` with `alloc`, set `default-features = false`. This build
  forbids unsafe code in the crate.
- Enable `parallel` for `encode_parallel` and `encode_into_parallel`.
  They use the current Rayon pool and produce the same bytes as sequential
  encoding for byte images. It also adds a `_parallel` variant of `decode`,
  `decode_into`, `decode_hdr` and `decode_hdr_into`.
- Enable `simd-diagnostics` to select a supported backend for a test process
  with `TEXENC_SIMD`. The `identity` example prints encoded bytes for comparison.

## Claims

On a sealed test set of 30 CC0 inputs from 13 assets, using single-thread
instruction cost and visible-texel quality metrics:

- BC4 Balanced matches rusty_dds quality (pooled SSIM margin +7.6e-7) at
  0.86x its single-thread instruction cost.
- BC5 Balanced uses 0.80x the single-thread instruction cost of rusty_dds,
  with +0.13 dB pooled PSNR.

On other measured sets:

- BC5 with `Bc45Fit::PeakBounded` encodes packed RG8 input in 1.66x Intel's
  wall time (2.10x from RGBA8 input). It is slower than Intel; it adds the
  per-block peak-error bound described above.
- BC6H error (log-space RMSE) is equal to or lower than Intel ISPC's at Fast,
  Balanced and Quality on the 24-image HDR set below; exposure PSNR is within
  0.03 dB.
  There is no BC6H speed claim: Intel is faster at every preset.

BC7 has no performance claim. The earlier BC7 Quality result scored colour
only on texels with nonzero alpha; BC7 now scores colour on every texel by
default (straight alpha), so that result no longer describes the default
encoder. A new claim needs a new sealed test set. BC1 and BC3 are provided
without performance claims, and so are BC4 and BC5 Fast and Quality.

## How claims are measured

The test set was sealed before evaluation; format-specific subsets overlap
and are drawn from those 30 inputs, rather than 30 independent assets.
BC4 used nine inputs and BC5 used fourteen. Retired user-mode instructions
were counted only inside single-thread encode windows. PSNR pools squared
error and sample counts before taking logarithms; SSIM weights clipped 8x8
tiles by visible texel count. Both metrics use source-visible texels (all
texels for BC4/BC5). Pooled quality had to meet the reference, with each
texture and required channel losing at most 0.1 dB PSNR and 0.001 SSIM;
BC5 also had to pass the required R/G channel pools. An independent read-only
check reproduced the results from raw receipts. These results apply to this
test set and these metrics; they establish neither wall-time speed nor
multi-thread performance or quality on every unseen texture.

### Fuzzing

`fuzz/` holds five libFuzzer targets (run with `cargo +nightly fuzz run
<target>` from the repository root; seed corpora are in `fuzz/corpus/`):

- `bc6h_encode`: arbitrary f32 and binary16 bit patterns (NaN, infinities,
  subnormals, negative zero), RGB and RGBA, both signs, all presets, strided and
  non-multiple-of-four sizes, through `encode_hdr` and `encode_hdr_into`, then
  `decode_bc6h`. Checks the output length, equality of the two entry points, an
  untouched output tail, and finite unsigned decodes.
- `bc6h_decode`: arbitrary 16-byte blocks through `decode_bc6h`, both signs.
- `decode`: arbitrary blocks through `decode_into` and `decode_hdr_into`, every
  format, sizes up to 21x21, any stride. Checks the errors, untouched row
  padding and every texel against `bcdec_rs`. It is new and has had one minute
  (1,008,330 runs, no failure); the table below does not include it.
- `bc5_peak`: BC4 and BC5 `PeakBounded` at every preset on strided R8, RG8 and
  RGBA8 input. Checks determinism and that no block channel's peak byte error
  exceeds the range fit's, with a separate round-to-nearest BC4 decoder.
- `bc7_encode`: BC7 Fast, Balanced and Quality on RGBA8 images up to 23x23
  texels (strided, non-multiple-of-four) with opaque, cutout, transparent,
  near-opaque, near-transparent and noise alpha, and raw, few-colour and ramp
  colour. Checks that every block has a legal mode and decodes through the
  independent reference decoder in `tests/bc7_decoder.rs`, that `encode` equals
  `encode_into` and repeats, and that the first full block encodes identically
  alone and inside the image. With `BC7_DIGEST_LOG=<file>` it logs input and
  output digests, so a corpus replay under `TEXENC_SIMD=scalar` (build with
  `simd-diagnostics`, which the fuzz crate enables) can be compared with the
  dispatched backend byte for byte. Inputs whose first byte has the high bit
  set use a layout built for mutation: low bits choose Balanced or Quality, the
  rest is RGBA8 texels, 64 bytes per 4x4 block, up to six blocks in a row.

Method: cargo-fuzz 0.13.2, rustc 1.101.0-nightly (2026-10-04), AddressSanitizer,
debug assertions and overflow checks on, x86_64 with runtime-dispatched
SSE4.1/AVX2. Reach was measured first by replaying the seeds with LLVM
coverage: `bc6h_encode` seeds reached 93% of `bc6h.rs` lines and 82% of
`hdr.rs`. Each target then ran in 600 s segments on one core until a segment
added no coverage, then once more with `-rss_limit_mb=512`.

| Target | Segments (s) | Executions | Edges | Final reach | Crashes |
| --- | ---: | ---: | ---: | --- | ---: |
| `bc6h_encode` | 3 x 601 | 214,487 | 878 | `bc6h.rs` 93%, `hdr.rs` 88% of lines | 0 |
| `bc6h_decode` | 3 x 601 | 105,134,469 | 235 | decoder paths (`bc6h.rs` 22%, `hdr.rs` 4% of lines) | 0 |
| `bc5_peak` | 3 x 601 | 787,474 | 908 | `bc4.rs` 82% of lines | 0 |
| `bc7_encode` | 4 + 5 x 600 | 852,839 | 4,948 | `bc7_search.rs` 89%, `bc7_objective.rs` 79%, `bc7_fast.rs` 69%, `bc7_simd/avx2.rs` 87% of lines (seed replay) | 0 |

`bc7_encode` reach was measured first by replaying 120 generated seeds with LLVM
coverage: `bc7_search.rs` 25% of lines, `bc7_fast.rs` 73%, `bc7_objective.rs`
81%. Four 600 s segments from those seeds reached 4,930 edges (the last two
flat). `bc7_search.rs` holds the Balanced and Quality search, so the corpus was
then seeded with 1,500 inputs in the raw layout (a byte with the high bit set
whose low bits select Balanced or Quality, then 64 bytes of RGBA8 per 4x4
block): 150 real blocks per cohort, each at both presets, cut from development
textures (the training set and the second held-out set only). The cohorts are
detailed opaque, cutout, saturated, smooth gradient and alpha-blended (a ramp
alpha put on detailed blocks). Replaying only those seeds took `bc7_search.rs`
from 25% to 89% of lines, `budget.rs` to 93% and `avx2.rs` to 87%. Five more
600 s segments from the combined corpus reached 4,948 edges: 4,947 after the
first, 4,948 after the third, none added in the fourth and fifth. All segments
used `-rss_limit_mb=512` and exited 0. The final corpus (1,606 inputs) was
replayed with `-runs=0` under `TEXENC_SIMD=scalar`, `sse41`, `avx2` and the
default dispatch on an AVX2 machine: 1,605 inputs each, exit 0, and the sorted
per-input output digests of the four runs are identical. No panic, overflow,
illegal block or mismatch was found.

Every run exited 0 (including the 512 MB runs). The first `bc5_peak` run stopped
on its own check: the target's reference decoder truncated BC4 interpolants,
while the format rounds them. The fault was in the target, not the library; it
was corrected and `bc5_peak` was rerun from its seeds, which is the row above.
This establishes that about ten minutes of coverage-guided fuzzing per target
found no panic, overflow, out-of-bounds access or violated check on x86_64. It
does not cover NEON or WebAssembly code paths, other CPUs' dispatch choices,
or images larger than 23x23 texels.

#### 0.2.2 additions (BC5 row kernel, BC7 straight alpha)

`bc5_peak` now takes images up to 67 texels wide (rows of 1 to 17 blocks, so
every remainder of the SSE4.1 `PeakBounded` row kernel) and, with
`BC5_DIGEST_LOG=<file>`, logs input and output digests like `bc7_encode`.
`bc7_encode` now also picks `AlphaPolicy::IgnoreTransparentColour` (raw layout
bit 2; structured mode byte divided by three), can zero the alpha of every odd
block (raw layout bit 3), and under the default policy asserts that a fully
transparent block with at least four texels of visible colour (a channel of 16
or more) does not decode to black. A first version of that assertion covered
any zero-alpha texel with any colour and fired on legitimate output (a texel of
(1, 0, 0), then one of (46, 16, 0) in a block of mostly visible texels, where
the objective may trade that texel); it was narrowed to the case above.

Seeds: about 300 BC7 and 250 BC5 inputs cut from 41 development textures
(opaque, zero, cutout and ramp alpha, and the paired opacity maps) plus the
committed `bc5_peak` corpus. Reach from a seed replay with LLVM coverage:
`bc5_peak` reached `peak_row_sse41` (2,000 calls) and 82% of `bc4.rs` lines;
`bc7_encode` reached 85% of `bc7_search.rs`, 79% of `bc7_objective.rs` and 87%
of `avx2.rs` lines.

| Target | Segments | Edges | Result |
| --- | --- | ---: | --- |
| `bc5_peak` | 2 x 600 s (278,164 executions), edges 861 then 861 | 861 | exit 0, no crash |
| `bc7_encode` | 2 x 600 s after the fix (203,409 executions), edges 5,098 then 5,098 | 5,098 | exit 0, no crash |

The first `bc7_encode` run found an overflow in `peak_choice`
(`src/bc7_search.rs`): `p + PEAK_GAIN <= peak` on `u8` overflows when a
finalist's peak error is 255 (a panic with overflow checks on, a wrap in a
release build). Twenty-seven crashing inputs, one distinct fault, minimal input
14 bytes. The comparison is now `peak.checked_sub(p)`, all 27 inputs replay
without a crash, and `peak_choice_accepts_a_peak_error_of_255` in
`src/bc7_search.rs` covers it, so the inputs were not kept. The rows above are
the runs after the fix.

Backend equality: the working corpora were replayed with `-runs=0` under
`TEXENC_SIMD=scalar`, `sse41` and the default dispatch. `bc5_peak`: 1,027
inputs, identical sorted digests (`9b254c777fa8d799`), exit 0. `bc7_encode`:
3,152 inputs, identical sorted digests (`4ad9a0f03c73183b`), exit 0, before and
after the fix. Both on x86_64 with AVX2; `-rss_limit_mb=512`
throughout.

#### 0.2.3 additions (BC7 transparent SIMD kernels, rounds 3 and 4)

`bc7_encode` gained near-grey colour (structured colour style 4; raw layout bit
6) and, in the raw layout, forced all-255 alpha (bit 4) and 0/255 cutout alpha
(bit 5), next to the existing opaque, cutout, all-zero and noise alpha. It
asserts that an image whose alpha is 255 everywhere decodes to alpha exactly
255 under both alpha policies, on top of the legal-mode, `encode` equals
`encode_into`, repeat and block-independence checks. Fast, Balanced and Quality
run with `Opaque` and `IgnoreTransparentColour`. Scalar against dispatched SIMD
is compared by corpus replay with `BC7_DIGEST_LOG`, as above.

Seeds: the 310 inputs of the previous `bc7_encode` corpus plus 934 raw-layout
inputs cut from 1 to 6 real 4x4 blocks of the 4096x4096 development textures, each with a random choice of
preset and of the new flags. Reach from a seed replay with LLVM coverage
(104-input shards, 5,459 edges): `bc7_search.rs` 90%, `bc7_fast.rs` 83%,
`bc7_objective.rs` 70%, `bc7_simd/avx2.rs` 87% and `bc7_simd/kernels.rs` 99.5%
of lines.

| Target | Segments | Executions | Edges | Result |
| --- | --- | ---: | --- | --- |
| `bc7_encode` | 5 x 601 s on one core (50 CPU-minutes) | 173,403; 98,213; 93,212; 91,515; 93,275 | 5,459 at start; 6,176, 6,177, 6,178, 6,179, 6,179 | exit 0 each, no crash |

The fifth segment added no edge in 601 s. All segments used
`-rss_limit_mb=512` and `ASAN_OPTIONS=quarantine_size_mb=16`. The final corpus
(5,838 files, not committed) was replayed with `-runs=0` under
`TEXENC_SIMD=scalar`, `sse41`, `avx2` and the default dispatch: 5,837 logged
inputs each (one file is too short for either layout and returns before the check), exit 0, and
the sorted output digests of the four runs are identical (`bcaf50e7b52fadb5`
as the first 16 hex digits of their SHA-256). No panic, overflow, illegal block,
alpha mismatch or backend mismatch was found. It does not cover NEON or
WebAssembly, or images larger than 23x23 texels.

#### 0.2.4 additions (BC7 rotation search for two-colour opaque blocks)

`bc7_encode` unchanged; the corpus of the 0.2.3 campaign (5,838 inputs) was
rerun against the new Quality search. Two 600 s chunks on one core, 155,250
executions, coverage 6,181 and 6,181 (the second chunk added none), no crash.

## Licence

Licensed under either the [MIT licence](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.

## HDR RGB to BC6H

```rust
use texture_compressor::{encode_hdr, decode_bc6h, Effort, Format, HdrImageView, Settings};
let rgb = [2.0f32; 4 * 4 * 3];
let image = HdrImageView::rgb_f32(&rgb, 4, 4, 12)?;
let blocks = encode_hdr(image, &Settings::new(Format::Bc6hUf16, Effort::Balanced))?;
let block: &[u8; 16] = blocks[..16].try_into().expect("one block");
let half_rgb = decode_bc6h(block, Format::Bc6hUf16)?;
assert_eq!(half_rgb.len(), 16);
# Ok::<(), texture_compressor::Error>(())
```

`Bc6hUf16` stores unsigned HDR RGB; `Bc6hSf16` stores signed HDR RGB.
`HdrImageView::{rgb_f32,rgba_f32}` borrow float slices;
`{rgb_f16,rgba_f16}` borrow `u16` IEEE binary16 bit patterns.
HDR strides count samples, not bytes. Alpha is ignored. `encode_hdr_into`
writes into caller storage. Partial blocks replicate edge texels.
The byte-input `encode` API rejects BC6H, and HDR encoding rejects other formats.
NaN becomes zero; infinities and finite overflow clamp to ±65504. Unsigned
encoding additionally clamps negative values to zero. Subnormal values are
retained as input (compression can quantize them to zero); negative zero
normalizes to zero. The decoder returns exact binary16 RGB bits for every
mode and partition, including the signed format's possible negative infinity.
Reserved modes decode to black.

The encoder minimizes `Σ(T(source) - T(decoded))²` over RGB and texels,
where `T(x) = sign(x) * log2(1 + 16 * abs(x))`. The software `libm` implementation
and f64 accumulation keep this objective consistent across native and wasm.
All fourteen modes remain candidates. Partitions are ranked by a cheap
perceptual line-residual estimate, with endpoint pairs shared across modes.
Fast/Balanced/Quality evaluate the best 1/2/4 partitions plus all
single-subset modes, retain the preceding preset's result, then apply
1/1/1 damped Gauss-Newton fitting iterations. All 32 partitions remain eligible for selection.
Decoded binary16 objective values use an exact software-libm lookup table
shared by native and wasm; source objective values still use software libm.
Transformed endpoint admission precedes bitstream packing. The factor 16
gives shadow detail weight around radiance 1/16 instead of 1. Source preparation and partition estimates are shared across preset stages;
only newly admitted partitions need initial candidate evaluation. Pair distances
are computed once for eight blocks in structure-of-arrays form, with SSE4.1/AVX2
runtime dispatch and a byte-identical scalar fallback on other targets.
Endpoint search and refinement remain scalar, with no per-block heap allocation.
Integer endpoint quantisation uses a shift and local reconstruction comparisons;
an exhaustive test checks it against the former binary search.

The pruning, bounded refinement, and block batching strategy follows the ideas
in Intel's [ISPC Texture Compressor algorithm description, sections 2–4](https://github.com/GameTechDev/ISPCTextureCompressor/blob/master/ISPC%20Texture%20Compressor.pdf).
That document describes BC7 and maps SIMD instances to independent blocks;
these ideas are applied here to BC6H without copying its implementation.

The normative source is [Khronos Data Format Specification 1.4, §20.2 BC6H,
including the endpoint and block-layout tables](https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.html).
The endpoint perturbation strategy was informed by reading
[Microsoft DirectXTex](https://github.com/microsoft/DirectXTex/blob/main/DirectXTex/BC6HBC7.cpp);
its implementation was not copied. Decoder conformance is checked against
`bcdec_rs`, a dev-dependency only. Its signed-zero discrepancy is handled
explicitly: Khronos preserves the pre-scaling negative sign even when the
scaled magnitude becomes zero; a separate normative vector checks that bit. Intel's `intel_tex_2` is also dev-only.

The pinned [corpus manifest](tests/bc6h_manifest.json) records 24 public HDRIs,
source URLs, CC0 licences, source/crop SHA-256 hashes and center crop rectangles.
Selection uses the first 24 alphabetically sorted public HDRI asset IDs;
all crops are 64×64 with original radiance preserved. Recreate with
`python3 tools/bc6h_corpus.py <external-directory>` (requires NumPy and OpenCV).
Run `cargo run --release --example bc6h_measure -- <external-directory>` for
paired timings (alternating order, three rounds, median; same first-image warmup)
and quality against Intel fast/basic/slow settings for Fast/Balanced/Quality.
Both quality metrics pool RGB texels across exposures `[-4,-2,0,2,4]` EV.
Log RMSE compares `log2(1 + 2^EV*x)`. Exposure PSNR uses
Reinhard display values `v = 2^EV*x / (1 + 2^EV*x)`, peak 1, and pooled MSE.
Timing covers the complete corpus including allocations, excluding file I/O
and decoding. The Intel comparison is unsigned only; Intel's wrapper does not
expose signed encoding. These small fixed crops do not establish full-image
performance or quality on other content.

For native/wasm identity, build `bc6h_identity` for native and `wasm32-wasip1`,
then compare its binary stdout on the same external corpus directory.
`node tools/bc6h_wasi.cjs <binary.wasm> <external-directory>` runs the WASI
version. The stream includes signed/unsigned corpus encoding and decoding,
all presets, normalization cases, binary16 inputs, and arbitrary bitstreams
covering every mode and partition. `examples/identity.rs` separately covers
existing-format byte identity.

### BC6H comparison

Measured on 24 fixed 64×64 CC0 HDR crops with the methodology above.
Each quality value pools all five exposures; times are median complete-corpus
wall times from three alternating paired rounds on a shared AMD Ryzen 9
7945HX host (x86_64 Linux, Rust 1.98.1, release profile, intel_tex_2 0.5.0).
These are unsigned results; the independent decoder check covers both signs.

| Preset / Intel preset | Log RMSE ours / Intel | Exposure PSNR ours / Intel (dB) | Encode ms ours / Intel |
| --- | ---: | ---: | ---: |
| Fast / fast | 0.018242 / 0.018640 | 46.88 / 46.84 | 150.03 / 7.49 |
| Balanced / basic | 0.017771 / 0.017845 | 47.07 / 47.10 | 201.69 / 19.13 |
| Quality / slow | 0.017517 / 0.017640 | 47.17 / 47.20 | 322.43 / 91.25 |

Our log RMSE is at or below Intel's at all three presets. Intel encodes faster
at every preset, so there is no BC6H speed claim.
These paired timings were collected on a shared host and retain scheduling noise. Full-size images, other HDR content, signed
quality against Intel, and hardware GPU decoding are not qualified by this run.
