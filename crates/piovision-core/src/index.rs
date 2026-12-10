use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::DeckVisionError;
use crate::image_io::{RgbImage, decode_image_bytes, resize_rgb_cropped_into, resize_rgb_into, rgb_to_gray_bt601};
use fast_image_resize::{FilterType, ResizeAlg, Resizer};

pub const COARSE_W: u32 = 8;
pub const COARSE_H: u32 = 14;
pub const COARSE_LEN: usize = (COARSE_W as usize) * (COARSE_H as usize) * 3; // 336

pub const FINE_W: u32 = 35;
pub const FINE_H: u32 = 60;
pub const FINE_RGB_LEN: usize = (FINE_W as usize) * (FINE_H as usize) * 3; // 6300
pub const FINE_GRAY_LEN: usize = (FINE_W as usize) * (FINE_H as usize); // 2100

pub const INNER_MARGIN: f64 = 0.08;

const INDEX_MAGIC: &[u8; 4] = b"PIOV";
const INDEX_VERSION: u32 = 1;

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
    pub card_face: String,
    pub image_path: String,
}

#[derive(Debug, Clone)]
pub struct TemplateIndex {
    pub cards: Vec<CardAsset>,
    /// Flat row-major `[cards.len() * COARSE_LEN]`, zero-mean unit-L2 normalized.
    pub coarse_inner: Vec<f32>,
    /// Flat row-major `[cards.len() * FINE_RGB_LEN]`.
    pub fine_inner_rgb: Vec<u8>,
    /// Flat row-major `[cards.len() * FINE_RGB_LEN]`.
    pub fine_full_rgb: Vec<u8>,
    /// Flat row-major `[cards.len() * FINE_GRAY_LEN]`.
    pub fine_inner_gray: Vec<u8>,
}

#[inline]
pub fn compute_inner_crop_bounds(width: u32, height: u32, margin: f64) -> (u32, u32, u32, u32) {
    let x0 = ((width as f64) * margin) as u32;
    let x1 = ((width as f64) * (1.0 - margin)) as u32;
    let y0 = ((height as f64) * margin) as u32;
    let y1 = ((height as f64) * (1.0 - margin)) as u32;
    if x1 > x0 && y1 > y0 {
        (x0, y0, x1 - x0, y1 - y0)
    } else {
        (0, 0, width, height)
    }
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

pub fn extract_card_features(
    resizer: &mut Resizer,
    img: &RgbImage,
) -> (
    [f32; COARSE_LEN],
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
) {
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

    let (ix, iy, iw, ih) = compute_inner_crop_bounds(img.width, img.height, INNER_MARGIN);
    let mut fine_inner = vec![0u8; FINE_RGB_LEN];
    resize_rgb_cropped_into(
        resizer,
        img,
        ix,
        iy,
        iw,
        ih,
        FINE_W,
        FINE_H,
        &mut fine_inner,
        alg,
    );

    let mut fine_inner_gray = vec![0u8; FINE_GRAY_LEN];
    rgb_to_gray_bt601(&fine_inner, &mut fine_inner_gray);

    let mut coarse_rgb = [0u8; COARSE_LEN];
    resize_rgb_into(
        resizer,
        &fine_inner,
        FINE_W,
        FINE_H,
        COARSE_W,
        COARSE_H,
        &mut coarse_rgb,
        alg,
    );
    let mut coarse = [0.0f32; COARSE_LEN];
    normalize_coarse_descriptor(&coarse_rgb, &mut coarse);

    (coarse, fine_inner, fine_full, fine_inner_gray)
}

impl TemplateIndex {
    pub fn build_from_images(items: &[(CardAsset, RgbImage)]) -> Self {
        let features: Vec<_> = items
            .par_iter()
            .map_init(Resizer::new, |resizer, (_card, img)| {
                extract_card_features(resizer, img)
            })
            .collect();

        let n = items.len();
        let mut cards = Vec::with_capacity(n);
        let mut coarse_inner = Vec::with_capacity(n * COARSE_LEN);
        let mut fine_inner_rgb = Vec::with_capacity(n * FINE_RGB_LEN);
        let mut fine_full_rgb = Vec::with_capacity(n * FINE_RGB_LEN);
        let mut fine_inner_gray = Vec::with_capacity(n * FINE_GRAY_LEN);

        for ((card, _), (coarse, f_inner, f_full, f_gray)) in items.iter().zip(features) {
            cards.push(card.clone());
            coarse_inner.extend_from_slice(&coarse);
            fine_inner_rgb.extend_from_slice(&f_inner);
            fine_full_rgb.extend_from_slice(&f_full);
            fine_inner_gray.extend_from_slice(&f_gray);
        }

        Self {
            cards,
            coarse_inner,
            fine_inner_rgb,
            fine_full_rgb,
            fine_inner_gray,
        }
    }

    pub fn build_from_encoded_cards(
        items: &[(CardAsset, Vec<u8>)],
    ) -> Result<Self, DeckVisionError> {
        let decoded: Vec<(CardAsset, RgbImage)> = items
            .par_iter()
            .map(|(card, bytes)| {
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
                Ok((card.clone(), img))
            })
            .collect::<Result<Vec<_>, DeckVisionError>>()?;
        Ok(Self::build_from_images(&decoded))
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
        let total = 16
            + meta_len
            + pad
            + n * COARSE_LEN * 4
            + n * FINE_RGB_LEN
            + n * FINE_RGB_LEN
            + n * FINE_GRAY_LEN;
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
        out.extend_from_slice(&self.fine_inner_rgb);
        out.extend_from_slice(&self.fine_full_rgb);
        out.extend_from_slice(&self.fine_inner_gray);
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
        let fine_gray_bytes = n * FINE_GRAY_LEN;
        let expected_len = data_start + coarse_bytes + fine_rgb_bytes * 2 + fine_gray_bytes;
        if bytes.len() != expected_len {
            return Err(err("Template index payload length mismatch."));
        }

        let mut offset = data_start;
        let mut coarse_inner = Vec::with_capacity(n * COARSE_LEN);
        for chunk in bytes[offset..offset + coarse_bytes].chunks_exact(4) {
            coarse_inner.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        offset += coarse_bytes;

        let fine_inner_rgb = bytes[offset..offset + fine_rgb_bytes].to_vec();
        offset += fine_rgb_bytes;

        let fine_full_rgb = bytes[offset..offset + fine_rgb_bytes].to_vec();
        offset += fine_rgb_bytes;

        let fine_inner_gray = bytes[offset..offset + fine_gray_bytes].to_vec();

        Ok(Self {
            cards,
            coarse_inner,
            fine_inner_rgb,
            fine_full_rgb,
            fine_inner_gray,
        })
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
            card_face: "Ganyu".into(),
            image_path: "Ganyu.png".into(),
        };
        let img = RgbImage::new(70, 120, vec![123u8; 70 * 120 * 3]);
        let index = TemplateIndex::build_from_images(&[(card.clone(), img)]);
        let bytes = index.to_bytes().unwrap();
        let loaded = TemplateIndex::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.cards, vec![card]);
        assert_eq!(loaded.coarse_inner, index.coarse_inner);
        assert_eq!(loaded.fine_inner_rgb, index.fine_inner_rgb);
        assert_eq!(loaded.fine_full_rgb, index.fine_full_rgb);
        assert_eq!(loaded.fine_inner_gray, index.fine_inner_gray);
    }
}
