use piovision_core::index::TemplateIndex;
use piovision_core::recognize::{RecognitionTiming, recognize_rgba_image};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct CardDetail {
    id: i64,
    name: String,
    english_name: String,
    card_face: String,
    image_url: String,
}

#[derive(Serialize)]
struct WasmRecognitionResponse {
    characters: Vec<i64>,
    cards: Vec<i64>,
    code: String,
    character_details: Vec<CardDetail>,
    card_details: Vec<CardDetail>,
    timing: RecognitionTiming,
}

fn error_to_js(err: &piovision_core::error::DeckVisionError) -> JsValue {
    let payload = serde_json::to_string(err)
        .unwrap_or_else(|_| format!(r#"{{"error":"{}","message":"{}"}}"#, err.error, err.message));
    JsValue::from_str(&payload)
}

#[wasm_bindgen]
pub struct WasmEngine {
    index: TemplateIndex,
    endpoint: String,
}

#[wasm_bindgen]
impl WasmEngine {
    #[wasm_bindgen]
    pub fn from_atlas(
        meta_json: &[u8],
        atlas_rgba: &[u8],
        atlas_w: u32,
        atlas_h: u32,
        cols: u32,
        endpoint: String,
    ) -> Result<WasmEngine, JsValue> {
        let index = TemplateIndex::from_atlas_rgba(meta_json, atlas_rgba, atlas_w, atlas_h, cols)
            .map_err(|err| error_to_js(&err))?;
        Ok(Self {
            index,
            endpoint: endpoint.trim_end_matches('/').to_owned(),
        })
    }

    #[wasm_bindgen]
    pub fn card_count(&self) -> usize {
        self.index.cards.len()
    }

    #[wasm_bindgen]
    pub fn recognize_rgba_json(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        decode_ms: f64,
    ) -> Result<String, JsValue> {
        let (output, mut timing) = recognize_rgba_image(width, height, rgba, &self.index)
            .map_err(|err| error_to_js(&err))?;
        let extra_decode = decode_ms.max(0.0);
        timing.decode_ms += extra_decode;
        timing.total_ms += extra_decode;

        let to_detail = |id: i64| -> CardDetail {
            if let Some(card) = self.index.card_by_id(id) {
                let english_name = if card.english_name.is_empty() {
                    card.name.clone()
                } else {
                    card.english_name.clone()
                };
                CardDetail {
                    id,
                    name: card.name.clone(),
                    english_name,
                    card_face: card.card_face.clone(),
                    image_url: format!("{}/image/raw/{}", self.endpoint, card.card_face),
                }
            } else {
                CardDetail {
                    id,
                    name: id.to_string(),
                    english_name: id.to_string(),
                    card_face: String::new(),
                    image_url: String::new(),
                }
            }
        };

        let response = WasmRecognitionResponse {
            character_details: output.characters.iter().copied().map(to_detail).collect(),
            card_details: output.cards.iter().copied().map(to_detail).collect(),
            characters: output.characters,
            cards: output.cards,
            code: output.code,
            timing,
        };

        serde_json::to_string(&response).map_err(|e| {
            JsValue::from_str(&format!(
                r#"{{"error":"internal_server_error","message":"{}"}}"#,
                e
            ))
        })
    }
}
