//! Browser-only adapter. One RGBA8 image in, two decoded images and one BC7 payload out.
use texture_compressor::{
    decode, encode, refine_bc7_alpha_contours, refine_bc7_alpha_test, AlphaPolicy, Effort, Format,
    ImageView, Settings,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Comparison {
    before: Vec<u8>,
    after: Vec<u8>,
    payload: Vec<u8>,
    pub changes: usize,
}

#[wasm_bindgen]
impl Comparison {
    pub fn before(&self) -> Vec<u8> {
        self.before.clone()
    }
    pub fn after(&self) -> Vec<u8> {
        self.after.clone()
    }
    pub fn payload(&self) -> Vec<u8> {
        self.payload.clone()
    }
}

#[wasm_bindgen]
pub fn compare(
    rgba: &[u8],
    w: u32,
    h: u32,
    cut: u8,
    effort: u8,
    contours: bool,
) -> Result<Comparison, JsValue> {
    if w == 0 || h == 0 || w > 512 || h > 512 || rgba.len() != (4 * w * h) as usize {
        return Err("Expected one RGBA8 image of at most 512 by 512.".into());
    }
    let fail = |e: texture_compressor::Error| JsValue::from_str(&e.to_string());
    let image = ImageView::rgba8(rgba, w, h, w as usize * 4).map_err(fail)?;
    let preset = match effort {
        0 => Effort::Fast,
        1 => Effort::Balanced,
        2 => Effort::Quality,
        _ => return Err("Unknown preset".into()),
    };
    let config = Settings::new(Format::Bc7, preset)
        .with_alpha(AlphaPolicy::PreserveAlphaTest { threshold: cut });
    let mut payload = encode(image, &config).map_err(fail)?;
    let before = decode(&payload, Format::Bc7, w, h).map_err(fail)?;
    let refine = if contours {
        refine_bc7_alpha_contours
    } else {
        refine_bc7_alpha_test
    };
    let changes = refine(image, cut, &mut payload).map_err(fail)?;
    let after = decode(&payload, Format::Bc7, w, h).map_err(fail)?;
    Ok(Comparison {
        before,
        after,
        payload,
        changes,
    })
}
