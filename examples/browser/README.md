# Cutout Lab

Build a self-contained HTML file to compare two BC7 cutouts. The page runs the Rust encoder and decoder in a Web Worker. It uses no external services or assets. Open the file directly in a modern browser. This checkout also supports command-line comparisons through `cargo run --release --example bc7_filtered` at the repository root.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.114 --locked
bash examples/browser/build.sh
```

Open `examples/browser/Cutout-Lab.html`. Choose a sample, or load a PNG, JPEG or WebP. Images are decoded by the browser through a canvas, then scaled down to fit within 512 by 512. The measurements use the resulting RGBA8 bytes. Browsers can alter hidden colours during alpha conversion.

Both panels use the same `PreserveAlphaTest` input and preset. The right panel runs `refine_bc7_alpha_contours` for **Contour** or `refine_bc7_alpha_test` for **Grid**. The first estimates the area of mismatched silhouettes. The second requires an improvement on a fitted grid. Each count covers all subcell centers on the selected grid between adjacent texel centers. The 5 × 5 and 7 × 7 checks use different samples. Their error counts can increase. Single rows and columns extend the single texel on that axis for display. The Rust pass leaves these cases alone. When saving, record the displayed image dimensions. The download contains a single mip of raw BC7 blocks in row order without a file header.

## Optional browser check

From this directory, install Playwright locally, run `npx playwright install chromium` and run `node check.mjs`. The test exercises the local page, image upload, narrow layout, grid and policy controls, and verifies the byte length of a downloaded image. Pass a PNG path as the first argument to save a screenshot.
