# BC7 cutout decisions on a Vulkan GPU

Compare an RGBA8 alpha mask with three BC7 encodes at the same UVs.
The fragment shader samples real textures and records the four cutoff
decisions together in an R8Uint attachment. Readback counts the pixels
where the compressed image changes visibility.

Use a Vulkan GPU with BC texture support, Rust and Python 3.9+. This
standalone workspace keeps wgpu out of the library dependency graph.
The sample program refuses CPU adapters.

```sh
cd tools/gpu-cutout
cargo run --locked --release -p cutout-gpu --bin prepare -- cutout-data
cargo run --locked --features gpu -p cutout-gpu --bin sample -- cutout-data > results.csv
python3 summary.py results.csv
```

Use a fresh destination for each preparation. To include a local texture,
append its file path to the prepare command. Supply ten tightly packed
RGBA8 mip levels from 512×512 through 1×1 in one file (1,398,100 bytes,
no header). Repeat for additional textures. Pass the count of extra images
as the last argument to `summary.py`. File order maps to `input0`, `input1`
and so on. The summary rejects incomplete matrices, inconsistent counts
and duplicate records.

## What to compare

For each cutoff (96, 128 and 160), the quality encoder uses
`AlphaPolicy::PreserveAlphaTest`. Grid and contour refinement each start
from the same encoded blocks. The shader compares filtered alpha against
`(threshold - 0.5) / 255`. Texel centers must match for all three encodes.

| Case | Sampling |
| --- | --- |
| centers | One output pixel per texel at each mip |
| fixed, half | Four pixels per axis per texel, integral and half-mip |
| rotated, quarter | Rotated and shifted, integral and quarter-mip |
| clamped | Rotated and shifted, three-quarter mip, clamp to edge |
| oblique, aniso4 | Stretched and rotated, isotropic and up to 4× anisotropy |

The other cases repeat at the texture boundary. All use linear texel
and mip filtering. Derivatives and bias request the indicated levels.
Hardware controls actual LOD and anisotropic taps. The last mip clamps
at the end of the chain.

The CSV records image, cutoff, case, base mip, policy, samples, passing
source and output counts, disagreements, corrections and newly introduced
errors relative to quality. Summary columns `better`, `equal` and `worse`
compare contour with quality for individual image/cutoff/case/mip groups.
Totals weight pixels equally, so large levels and dense grids count more.

## Example result

On one GeForce RTX 4080 Laptop GPU with Vulkan, the two generated masks
(plume and wire) gave these results over 111,148,950 paired samples.

| Policy | Cutoff disagreements |
| --- | ---: |
| Quality | 256,893 |
| Grid | 256,505 |
| Contour | 256,499 |

Contour corrected 1,514 decisions and introduced 1,120 relative to quality.
It improved 99 groups, tied 335 and worsened 46. Grid won on the plume by
three decisions. Both refinements remain opt-in. Repeat on the content,
drivers and camera sampling patterns that matter for your application.
This pass measures cutoff disagreement. It does not measure temporal
flicker, RGB appearance, gameplay performance or cross-device agreement.
