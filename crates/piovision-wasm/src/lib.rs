use std::collections::HashMap;

use piovision_core::index::{CardAsset, TemplateIndex};
use piovision_core::recognize::{RecognitionTiming, recognize_image_bytes};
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

#[wasm_bindgen]
pub struct WasmEngine {
    index: TemplateIndex,
    endpoint: String,
}

#[wasm_bindgen]
impl WasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(templates_bytes: &[u8], endpoint: String) -> Result<WasmEngine, JsValue> {
        let index = TemplateIndex::from_bytes(templates_bytes).map_err(|err| {
            let payload = serde_json::to_string(&err)
                .unwrap_or_else(|_| format!(r#"{{"error":"{}","message":"{}"}}"#, err.error, err.message));
            JsValue::from_str(&payload)
        })?;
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
    pub fn recognize_json(&self, image_bytes: &[u8]) -> Result<String, JsValue> {
        let (output, timing) = recognize_image_bytes(image_bytes, &self.index).map_err(|err| {
            let payload = serde_json::to_string(&err)
                .unwrap_or_else(|_| format!(r#"{{"error":"{}","message":"{}"}}"#, err.error, err.message));
            JsValue::from_str(&payload)
        })?;

        let by_id: HashMap<i64, &CardAsset> =
            self.index.cards.iter().map(|c| (c.id, c)).collect();
        let to_detail = |id: i64| -> CardDetail {
            if let Some(card) = by_id.get(&id) {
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
