use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::DeckVisionError;
use crate::image_io::{RgbImage, decode_image_bytes, resize_rgb_into};

pub const COARSE_W: u32 = 8;
pub const COARSE_H: u32 = 14;
pub const COARSE_LEN: usize = (COARSE_W as usize) * (COARSE_H as usize) * 3; // 336

pub const FINE_W: u32 = 35;
pub const FINE_H: u32 = 60;
pub const FINE_RGB_LEN: usize = (FINE_W as usize) * (FINE_H as usize) * 3; // 6300

// 8% inner crop inside the 35x60 fine template grid.
pub const FINE_INNER_X0: usize = 3;
pub const FINE_INNER_X1: usize = 32; // width = 29
pub const FINE_INNER_Y0: usize = 5;
pub const FINE_INNER_Y1: usize = 55; // height = 50
pub const FINE_INNER_W: u32 = (FINE_INNER_X1 - FINE_INNER_X0) as u32;
pub const FINE_INNER_H: u32 = (FINE_INNER_Y1 - FINE_INNER_Y0) as u32;
pub const FINE_INNER_PIXELS: usize = (FINE_INNER_X1 - FINE_INNER_X0) * (FINE_INNER_Y1 - FINE_INNER_Y0); // 1450
pub const FINE_INNER_RGB_LEN: usize = FINE_INNER_PIXELS * 3; // 4350

const INDEX_MAGIC: &[u8; 4] = b"PIOV";
const INDEX_VERSION: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CardKind {
    Character,
    Action,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardAsset {
    pub id: i64,
    pub share_id: u16,
    pub kind: CardKind,
    pub name: String,
    #[serde(default)]
    pub english_name: String,
    pub card_face: String,
    #[serde(default)]
    pub image_path: String,
}

#[derive(Debug, Clone)]
pub struct TemplateIndex {
    pub cards: Vec<CardAsset>,
    /// Flat row-major `[cards.len() * COARSE_LEN]`, zero-mean unit-L2 normalized.
    pub coarse_inner: Vec<f32>,
    /// Flat row-major `[cards.len() * FINE_RGB_LEN]`.
    pub fine_full_rgb: Vec<u8>,
}

#[inline]
pub fn normalize_coarse_descriptor(rgb_8x14: &[u8], out: &mut [f32; COARSE_LEN]) {
    let mut sum = 0.0f32;
    for (i, &b) in rgb_8x14.iter().enumerate() {
        let v = b as f32;
        out[i] = v;
        sum += v;
    }
    let mean = sum / (COARSE_LEN as f32);
    let mut norm_sq = 0.0f32;
    for v in out.iter_mut() {
        let d = *v - mean;
        *v = d;
        norm_sq += d * d;
    }
    if norm_sq > 1e-6 {
        let inv_norm = 1.0f32 / norm_sq.sqrt();
        for v in out.iter_mut() {
            *v *= inv_norm;
        }
    } else {
        out.fill(0.0);
    }
}

#[inline]
pub fn extract_coarse_from_fine_full(
    resizer: &mut Resizer,
    fine_full: &[u8],
    coarse_rgb: &mut [u8; COARSE_LEN],
    coarse_out: &mut [f32; COARSE_LEN],
) {
    debug_assert_eq!(fine_full.len(), FINE_RGB_LEN);
    let src_img =
        ImageRef::new(FINE_W, FINE_H, fine_full, PixelType::U8x3).expect("valid fine template");
    let mut dst_img =
        Image::from_slice_u8(COARSE_W, COARSE_H, coarse_rgb, PixelType::U8x3)
            .expect("valid coarse template");
    let options = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear))
        .crop(
            FINE_INNER_X0 as f64,
            FINE_INNER_Y0 as f64,
            FINE_INNER_W as f64,
            FINE_INNER_H as f64,
        );
    resizer
        .resize(&src_img, &mut dst_img, &options)
        .expect("coarse crop resize succeeds");
    normalize_coarse_descriptor(coarse_rgb, coarse_out);
}

pub fn extract_card_feature(resizer: &mut Resizer, img: &RgbImage) -> ([f32; COARSE_LEN], Vec<u8>) {
    let alg = ResizeAlg::Convolution(FilterType::Bilinear);
    let mut fine_full = vec![0u8; FINE_RGB_LEN];
    resize_rgb_into(
        resizer,
        &img.data,
        img.width,
        img.height,
        FINE_W,
        FINE_H,
        &mut fine_full,
        alg,
    );

    let mut coarse_rgb = [0u8; COARSE_LEN];
    let mut coarse = [0.0f32; COARSE_LEN];
    extract_coarse_from_fine_full(resizer, &fine_full, &mut coarse_rgb, &mut coarse);
    (coarse, fine_full)
}

pub fn extract_feature_from_bytes(
    bytes: &[u8],
) -> Result<([f32; COARSE_LEN], Vec<u8>), DeckVisionError> {
    let img = decode_image_bytes(bytes)?;
    let mut resizer = Resizer::new();
    Ok(extract_card_feature(&mut resizer, &img))
}

impl TemplateIndex {
    pub fn build_from_images(items: &[(CardAsset, RgbImage)]) -> Self {
        #[cfg(feature = "parallel")]
        let features: Vec<_> = items
            .par_iter()
            .map_init(Resizer::new, |resizer, (card, img)| {
                let (coarse, fine_full) = extract_card_feature(resizer, img);
                (card.clone(), coarse, fine_full)
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let features: Vec<_> = {
            let mut resizer = Resizer::new();
            items
                .iter()
                .map(|(card, img)| {
                    let (coarse, fine_full) = extract_card_feature(&mut resizer, img);
                    (card.clone(), coarse, fine_full)
                })
                .collect()
        };
        Self::from_card_features(features)
    }

    pub fn from_card_features(items: Vec<(CardAsset, [f32; COARSE_LEN], Vec<u8>)>) -> Self {
        let n = items.len();
        let mut cards = Vec::with_capacity(n);
        let mut coarse_inner = Vec::with_capacity(n * COARSE_LEN);
        let mut fine_full_rgb = Vec::with_capacity(n * FINE_RGB_LEN);

        for (card, coarse, f_full) in items {
            cards.push(card);
            coarse_inner.extend_from_slice(&coarse);
            fine_full_rgb.extend_from_slice(&f_full);
        }

        Self {
            cards,
            coarse_inner,
            fine_full_rgb,
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, DeckVisionError> {
        let meta = serde_json::to_vec(&self.cards).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Failed to serialize template metadata.",
                json!({ "cause": e.to_string() }),
            )
        })?;
        let n = self.cards.len();
        let meta_len = meta.len();
        let pad = (4 - (meta_len % 4)) % 4;
        let total = 16 + meta_len + pad + n * COARSE_LEN * 4 + n * FINE_RGB_LEN;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(&(meta_len as u32).to_le_bytes());
        out.extend_from_slice(&meta);
        out.resize(out.len() + pad, 0);
        for &v in &self.coarse_inner {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.fine_full_rgb);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeckVisionError> {
        let err = |msg: &str| DeckVisionError::new("asset_cache_invalid", msg);
        if bytes.len() < 16 || &bytes[0..4] != INDEX_MAGIC {
            return Err(err("Template index magic mismatch."));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != INDEX_VERSION {
            return Err(err("Template index version mismatch."));
        }
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let meta_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let pad = (4 - (meta_len % 4)) % 4;
        let meta_end = 16usize.checked_add(meta_len).ok_or_else(|| err("Corrupt header."))?;
        let data_start = meta_end.checked_add(pad).ok_or_else(|| err("Corrupt header."))?;
        if bytes.len() < data_start {
            return Err(err("Truncated template metadata."));
        }

        let cards: Vec<CardAsset> = serde_json::from_slice(&bytes[16..meta_end])
            .map_err(|_| err("Corrupt template metadata JSON."))?;
        if cards.len() != n {
            return Err(err("Card count mismatch in template index."));
        }

        let coarse_bytes = n * COARSE_LEN * 4;
        let fine_rgb_bytes = n * FINE_RGB_LEN;
        let expected_len = data_start + coarse_bytes + fine_rgb_bytes;
        if bytes.len() != expected_len {
            return Err(err("Template index payload length mismatch."));
        }

        let mut offset = data_start;
        let mut coarse_inner = Vec::with_capacity(n * COARSE_LEN);
        for chunk in bytes[offset..offset + coarse_bytes].chunks_exact(4) {
            coarse_inner.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        offset += coarse_bytes;

        let fine_full_rgb = bytes[offset..offset + fine_rgb_bytes].to_vec();

        Ok(Self {
            cards,
            coarse_inner,
            fine_full_rgb,
        })
    }

    pub fn build_from_encoded_cards(
        items: &[(CardAsset, Vec<u8>)],
    ) -> Result<Self, DeckVisionError> {
        let map_card = |resizer: &mut Resizer, (card, bytes): &(CardAsset, Vec<u8>)| {
            let img = decode_image_bytes(bytes).map_err(|e| {
                DeckVisionError::with_details(
                    "asset_cache_invalid",
                    "A cached card-face image is unreadable; refresh assets.",
                    json!({
                        "card_face": card.card_face,
                        "path": card.image_path,
                        "cause": e.message,
                    }),
                )
            })?;
            let (coarse, fine_full) = extract_card_feature(resizer, &img);
            Ok((card.clone(), coarse, fine_full))
        };

        #[cfg(feature = "parallel")]
        let features: Vec<(CardAsset, [f32; COARSE_LEN], Vec<u8>)> = items
            .par_iter()
            .map_init(Resizer::new, |resizer, item| map_card(resizer, item))
            .collect::<Result<Vec<_>, DeckVisionError>>()?;
        #[cfg(not(feature = "parallel"))]
        let features: Vec<(CardAsset, [f32; COARSE_LEN], Vec<u8>)> = {
            let mut resizer = Resizer::new();
            items
                .iter()
                .map(|item| map_card(&mut resizer, item))
                .collect::<Result<Vec<_>, DeckVisionError>>()?
        };
        Ok(Self::from_card_features(features))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_index_round_trip() {
        let card = CardAsset {
            id: 1101,
            share_id: 1,
            kind: CardKind::Character,
            name: "Ganyu".into(),
            english_name: "Ganyu".into(),
            card_face: "Ganyu".into(),
            image_path: "Ganyu.png".into(),
        };
        let img = RgbImage::new(70, 120, vec![123u8; 70 * 120 * 3]);
        let index = TemplateIndex::build_from_images(&[(card.clone(), img)]);
        let bytes = index.to_bytes().unwrap();
        let loaded = TemplateIndex::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.cards, vec![card]);
        assert_eq!(loaded.coarse_inner, index.coarse_inner);
        assert_eq!(loaded.fine_full_rgb, index.fine_full_rgb);
    }
}
