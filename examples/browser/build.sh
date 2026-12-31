#!/usr/bin/env bash
# Build the portable HTML without an HTTP server or external assets.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(wasm-bindgen --version)" != "wasm-bindgen 0.2.114" ]]; then
    echo "Install wasm-bindgen-cli 0.2.114 before building." >&2
    exit 1
fi
cargo build --locked --release --target wasm32-unknown-unknown -p cutout-browser
target=$(cargo metadata --locked --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
wasm-bindgen --target no-modules --no-typescript --remove-name-section --out-dir "$tmp" \
  "$target/wasm32-unknown-unknown/release/cutout_browser.wasm"
python3 - "$tmp" <<'PY'
from pathlib import Path
import base64, json,sys
tmp=Path(sys.argv[1])
wasm=base64.b64encode((tmp/'cutout_browser_bg.wasm').read_bytes()).decode('ascii')
worker=(tmp/'cutout_browser.js').read_text()+'\n'+Path('worker.js').read_text().replace('__BINARY__',wasm)
html=Path('index.html').read_text().replace('__WORKER__',json.dumps(worker).replace('<',r'\u003c'))
Path('Cutout-Lab.html').write_text(html)
print('Cutout-Lab.html',len(html.encode('utf-8')),'bytes')
PY
