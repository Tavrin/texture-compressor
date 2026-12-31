# Changelog

## [0.2.7]

2026-12-31

### Added

- Refine BC7 cutouts after encoding each mip with `PreserveAlphaTest`.
  `refine_bc7_alpha_test` reduces cutoff errors on at least one of two
  bilinear grids without increasing either count. `refine_bc7_alpha_contours`
  also considers edges between grid samples. Both preserve decoded RGB,
  exact zero alpha and per-texel cutoff decisions. Both are optional and
  ordinary encoding is unchanged.
- Compare both passes on four sampling grids with `bc7_filtered`, or run
  [Cutout Lab](https://github.com/Tavrin/texture-compressor/blob/v0.2.7/examples/browser/README.md) offline in WebAssembly.
  The [Vulkan comparison](https://github.com/Tavrin/texture-compressor/blob/v0.2.7/tools/gpu-cutout/README.md) counts corrected
  and newly introduced disagreements across eight sampling cases. Results
  can vary with filtering and mip selection.
- Measure angular error in a BC5 normal map mip chain with `bc5_normals`.
- Use `core::error::Error` with the `std` feature disabled.

## [0.2.6]

2026-12-30

### Added

- Decoding of whole images: `decode` and `decode_into` for BC1, BC2, BC3, BC4,
  BC5 and BC7, including signed BC4 and BC5, and `decode_hdr` and
  `decode_hdr_into` for BC6H. The `parallel` feature adds a `_parallel` variant
  of each. `DecodeFormat` names every readable format and converts from
  `Format`, so read-only formats cannot be passed to `encode`.
- Single-block decoders `decode_bc1`, `decode_bc1_opaque`, `decode_bc2`,
  `decode_bc3`, `decode_bc4`, `decode_bc4_snorm`, `decode_bc5`,
  `decode_bc5_snorm` and `decode_bc7`, next to the existing `decode_bc6h`.
- `Error::UnsupportedFormat`, a `decode` fuzz target and the `decode_measure`
  example.

### Changed

- `decode_bc6h` is faster and returns the same values.
- The messages of `Error::InvalidStride`, `Error::ShortInput` and
  `Error::ShortOutput` now fit decoding too.

## [0.2.5]

2026-12-30

### Added

- BC7 can preserve every decoded texel's inclusive alpha test with
  `AlphaPolicy::PreserveAlphaTest { threshold }`. Use `AlphaCoverage` to
  adjust the passing count of caller-filtered RGBA8 mip levels. The
  `bc7_mips` example measures coverage and decision changes separately.
  Quality refines alpha at cutoff crossings inside a block. It can
  switch between selectors with identical decoded RGB while keeping
  the exact texel mask. Filtered samples can still cross the cutoff
  more often than with the default policy.
  Existing settings keep their previous behavior.
- BC7 now supports `Settings::with_alpha(AlphaPolicy::PreserveZeroAlpha)` at
  all three effort levels. Zero-alpha texels decode with exactly zero alpha.
  Colour and nonzero alpha remain lossy. Existing policies and blocks without
  zero alpha retain their earlier bytes. See the `bc7_cutout` example for a
  decoded comparison. Thanks to @rowanG077 for the original contribution
  in [#11](https://github.com/Tavrin/texture-compressor/pull/11).
- The `bc7_dds` example writes a BC7_UNORM DDS from a generated fern or
  packed RGBA8 input. It verifies zero alpha and the cutoff at 128 on each
  decoded mip before writing. These checks apply before texture sampling.

### Changed

- BC7 Balanced and Quality reuse colour statistics when ranking rotations
  and partitions. The SIMD path uses an exact integer selector projection
  and scores mode-6 seeds across opaque blocks in parallel. Search budgets,
  selector tie-breaking and default settings are unchanged.
- The `identity` example now covers mixed opaque and transparent blocks
  with all BC7 alpha policies at all three efforts. For this fixture, x86-64
  scalar, SSE4.1, AVX2 and WebAssembly SIMD128 produced identical bytes
  before and after the opaque BC7 optimization.

## [0.2.4] - 2026-11-04

### Changed

- BC7 Quality tries every mode-5 rotation on opaque blocks with at most two colours,
  recovering exact fits missed by tied variance estimates that do not account
  for endpoint quantization. Other blocks retain their earlier search breadth.

## [0.2.3] - 2026-11-04

### Changed

- BC7 Balanced and Quality encode opaque blocks faster: the least-squares
  sums and the three-subset partition estimates use the SSE4.1, AVX2, NEON and wasm simd128 kernels; selector
  batches below the error cutoff are added at once; subset representatives
  come from a byte table; and the dispatch helpers are inlined, so builds
  with many codegen units keep the hot calls direct. These steps produce
  the same bytes as before.
- BC7 Balanced and Quality take a second look at opaque blocks whose best
  candidate has a channel error of 10 or more: every rough candidate of the
  search that was not refined is ranked by its largest channel error, and
  the two lowest are refined. One of them replaces the winner when its largest channel error
  is lower and its squared error is at most a quarter higher. This lowers
  texture-wide maximum errors on a few textures. Balanced and Quality
  output bytes change on opaque blocks; Fast is unchanged.
- BC7 Balanced and Quality refine more candidates on hard blocks: for
  opaque blocks with a channel error of 10 or more, already-refined
  finalists also get the second look's quarter allowance, and one extra
  rough candidate within 32 of the best error is refined. Quality also
  stops a lower block peak from raising the colour peak above the larger
  of the winner's colour peak and the candidate's own alpha peak. This
  lowers per-channel peak and PSNR losses on near-grey and cutout
  textures. Balanced and Quality output bytes change; Fast and the
  `IgnoreTransparentColour` output are unchanged.

- BC7 Balanced and Quality encode blocks with transparent texels faster:
  the weighted search shares its per-texel sums across colour channels and
  ranks partitions with SSE4.1, AVX2, NEON and wasm simd128 kernels. Output
  bytes are unchanged, and every backend produces the scalar bytes.
- BC7 least-squares endpoint fits accumulate in 32-bit integers (exact for
  16 texels), with the same output.

## [0.2.2] - 2026-11-03

### Fixed

- BC7 Balanced and Quality wrote black colour (RGB 0) wherever source alpha
  was 0, because their search scored colour only on texels with nonzero
  alpha. They now treat alpha as straight and score colour on every texel,
  so colour under zero alpha survives filtering, mipmapping and later
  premultiplication.

### Changed

- BC7 Balanced and Quality end each block with a peak-aware choice: when the
  lowest-error candidate has a channel error of 6 or more, a refined
  candidate with a lower largest channel error and at most 1/8 more squared
  error is taken instead. This lowers the texture-wide maximum byte error at
  a small cost in PSNR. Balanced and Quality output bytes change; Fast and
  the `IgnoreTransparentColour` policy keep their 0.2.1 output.
- The README no longer carries the BC7 Quality performance claim: it was
  measured on texels with nonzero alpha only and does not describe the new
  default. BC7 has no performance claim until a new sealed set is evaluated.

### Added

- `AlphaPolicy::IgnoreTransparentColour` (BC7 only) reproduces the 0.2.1
  Balanced and Quality output byte for byte, as an explicit opt-in for
  premultiplied input or cutouts whose transparent texels are never filtered.
  Other formats reject it with `Error::UnsupportedPolicy`.
### Changed

- BC5 `PeakBounded` Fast and Balanced on x86_64 (SSE4.1) now encodes each block
  row in one vector kernel that deinterleaves R and G with byte shuffles
  straight into registers. The previous per-block gather wrote 16 single bytes
  and reloaded them as one vector, which stalled on store forwarding, and the
  per-block call did not inline in builds with several codegen units. Output
  bytes are unchanged. On 28 consumer textures (single pinned core, RG8 packed
  inside the timed span for both encoders) the pooled time against Intel ISPC
  went from 2.0x to 0.78x with codegen-units = 16, and from 1.6x to 0.79x with
  codegen-units = 1.

## [0.2.1] - 2026-11-03

### Changed

- BC7 Balanced and Quality now spend a fixed per-block work budget instead of
  adapting effort to block difficulty, so encode time no longer depends on how
  hard the content is. Candidates are chosen by cheap estimates, partition
  ranking and the palette selector run across several representatives per
  vector (SSE4.1, AVX2, NEON and wasm simd128 paths), and the mode 2 search is
  removed; no preset emits BC7 mode 2 (the decoder still reads it). Balanced and
  Quality output bytes change. Fast output is unchanged on the identity sample.
  Output stays identical across SIMD levels, thread counts and native/wasm.
- No BC7 performance claim is made for this change.

## [0.2.0] - 2026-10-31

### Added

- BC6H encoding, unsigned (`Format::Bc6hUf16`) and signed (`Format::Bc6hSf16`),
  from strided RGB(A) f32 and binary16 slices through `encode_hdr`,
  `encode_hdr_into` and `HdrImageView`, with HDR input normalisation and a
  bit-exact block decoder, `decode_bc6h`.
- HDR perceptual objective, pinned CC0 corpus manifest, independent decoder
  conformance tests and reproducible Intel comparison and wasm identity tools.
- Opt-in `Settings::bc45_fit = Bc45Fit::PeakBounded` for BC4/BC5. Fast and
  Balanced use a direct range fit; Quality retains bounded refinement.
  Refinement bounds each block's channel peak error by its range fit while
  retaining or lowering its squared error. BC5 also checks its worst positive-Z
  normal score against the range fit. Existing presets keep their bytes.
- `Settings::with_alpha` and `Settings::with_bc45_fit`.

### Changed

- `Format`, `Effort`, `AlphaPolicy`, `Bc45Fit`, `Error` and `Settings` are now
  `#[non_exhaustive]`: downstream matches need wildcard arms, and `Settings`
  can no longer be built with a struct literal outside the crate. Build it with
  `Settings::new` plus `with_alpha` and `with_bc45_fit`.
- `Settings` gains the `bc45_fit` field. `Format` gains `Bc6hUf16` and
  `Bc6hSf16`.
- BC6H search cost is reduced with exact decoded-half objective tables, shared
  endpoint estimates and candidate preparation, ranked partitions, cached
  partition distances, eight-block SSE4.1/AVX2 pair-distance evaluation with
  byte-identical scalar and wasm output, and exact integer endpoint
  quantisation.

### Claims

- BC6H log-RMSE quality is at or below Intel ISPC's at Fast, Balanced and
  Quality on the 24-image HDR set (exposure PSNR is within 0.03 dB). No BC6H
  speed claim: Intel's encoder is faster at every preset.
- BC5 `PeakBounded` encodes in 1.66x Intel's wall time on packed RG8 input.
  This is slower than Intel, not faster; the claim is the peak-error bound.

## [0.1.1] - 2026-10-30

- `Error` implements `Display`, and `std::error::Error` with the `std`
  feature, so `?` converts it into `Box<dyn std::error::Error>`.

## [0.1.0] - 2026-10-30

- Initial release with BC1, BC3, BC4, BC5 and BC7 encoding and Fast,
  Balanced and Quality presets.
- Accept strided R8, RG8 and RGBA8 inputs, replicate partial block edges,
  and return raw compressed blocks or encode into a caller-provided buffer.
- Support native and WebAssembly targets, scalar `no_std` with `alloc`,
  optional SIMD, and optional parallel encoding through Rayon.
- Document the scoped BC4/BC5 Balanced comparisons in the README.
- Require Rust 1.98 or later.
