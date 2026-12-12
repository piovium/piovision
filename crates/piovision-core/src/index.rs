use std::collections::HashMap;

use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::DeckVisionError;
#[cfg(feature = "decode")]
use crate::image_io::{decode_image_bytes, encode_jpeg_bytes};
use crate::image_io::{RgbImage, resize_rgb_into, rgba_to_rgb};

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

pub const ATLAS_COLS: u32 = 32;
pub const ATLAS_TILE_W: u32 = 48;
pub const ATLAS_TILE_H: u32 = 64;
pub const ATLAS_JPEG_QUALITY: u8 = 92;

#[cfg(feature = "decode")]
const INDEX_MAGIC: &[u8; 4] = b"PIOV";
#[cfg(feature = "decode")]
const INDEX_VERSION: u32 = 4;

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
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub image_path: String,
}

#[derive(Debug, Clone)]
pub struct TemplateIndex {
    pub cards: Vec<CardAsset>,
    /// Flat row-major `[cards.len() * COARSE_LEN]`, zero-mean unit-L2 normalized.
    pub coarse_inner: Vec<f32>,
    /// Flat row-major `[cards.len() * FINE_RGB_LEN]`.
    pub fine_full_rgb: Vec<u8>,
    /// Flat row-major `[cards.len() * FINE_INNER_PIXELS]`, BT.601 luma derived in-memory.
    pub fine_inner_gray: Vec<u8>,
    /// Fast ID lookup table derived in-memory.
    pub id_to_idx: HashMap<i64, usize>,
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

#[inline]
pub fn extract_inner_gray_from_fine_full(fine_full: &[u8], out: &mut [u8]) {
    debug_assert_eq!(fine_full.len(), FINE_RGB_LEN);
    debug_assert_eq!(out.len(), FINE_INNER_PIXELS);
    let stride = (FINE_W as usize) * 3;
    let x_start = FINE_INNER_X0 * 3;
    let x_end = FINE_INNER_X1 * 3;
    let inner_w = FINE_INNER_W as usize;

    for (row_idx, y) in (FINE_INNER_Y0..FINE_INNER_Y1).enumerate() {
        let row_off = y * stride;
        let src_row = &fine_full[row_off + x_start..row_off + x_end];
        let dst_row = &mut out[row_idx * inner_w..(row_idx + 1) * inner_w];
        for (px, dst) in src_row.as_chunks::<3>().0.iter().zip(dst_row.iter_mut()) {
            *dst = ((77 * (px[0] as u32) + 150 * (px[1] as u32) + 29 * (px[2] as u32) + 128) >> 8)
                as u8;
        }
    }
}

pub fn extract_card_feature(resizer: &mut Resizer, img: &RgbImage) -> ([f32; COARSE_LEN], Vec<u8>) {
    let alg = ResizeAlg::Convolution(FilterType::Bilinear);
    let mut fine_full = vec![0u8; FINE_RGB_LEN];
    resize_rgb_into(resizer, img, (FINE_W, FINE_H), &mut fine_full, alg);

    let mut coarse_rgb = [0u8; COARSE_LEN];
    let mut coarse = [0.0f32; COARSE_LEN];
    extract_coarse_from_fine_full(resizer, &fine_full, &mut coarse_rgb, &mut coarse);
    (coarse, fine_full)
}

#[cfg(feature = "decode")]
pub fn extract_feature_from_bytes(
    bytes: &[u8],
) -> Result<([f32; COARSE_LEN], Vec<u8>), DeckVisionError> {
    let img = decode_image_bytes(bytes)?;
    let mut resizer = Resizer::new();
    Ok(extract_card_feature(&mut resizer, &img))
}

impl TemplateIndex {
    pub fn card_by_id(&self, id: i64) -> Option<&CardAsset> {
        self.id_to_idx.get(&id).and_then(|&idx| self.cards.get(idx))
    }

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
        let mut fine_inner_gray = vec![0u8; n * FINE_INNER_PIXELS];
        let mut id_to_idx = HashMap::with_capacity(n);

        for (idx, (card, coarse, f_full)) in items.into_iter().enumerate() {
            id_to_idx.insert(card.id, idx);
            extract_inner_gray_from_fine_full(
                &f_full,
                &mut fine_inner_gray[idx * FINE_INNER_PIXELS..(idx + 1) * FINE_INNER_PIXELS],
            );
            cards.push(card);
            coarse_inner.extend_from_slice(&coarse);
            fine_full_rgb.extend_from_slice(&f_full);
        }

        Self {
            cards,
            coarse_inner,
            fine_full_rgb,
            fine_inner_gray,
            id_to_idx,
        }
    }

    pub fn from_fine_rgb(cards: Vec<CardAsset>, fine_full_rgb: Vec<u8>) -> Self {
        let n = cards.len();
        debug_assert_eq!(fine_full_rgb.len(), n * FINE_RGB_LEN);
        let mut id_to_idx = HashMap::with_capacity(n);
        for (idx, card) in cards.iter().enumerate() {
            id_to_idx.insert(card.id, idx);
        }

        #[cfg(feature = "parallel")]
        let derived: Vec<([f32; COARSE_LEN], [u8; FINE_INNER_PIXELS])> = fine_full_rgb
            .par_chunks_exact(FINE_RGB_LEN)
            .map_init(Resizer::new, |resizer, f_full| {
                let mut coarse_rgb = [0u8; COARSE_LEN];
                let mut coarse = [0.0f32; COARSE_LEN];
                extract_coarse_from_fine_full(resizer, f_full, &mut coarse_rgb, &mut coarse);
                let mut inner_gray = [0u8; FINE_INNER_PIXELS];
                extract_inner_gray_from_fine_full(f_full, &mut inner_gray);
                (coarse, inner_gray)
            })
            .collect();

        #[cfg(not(feature = "parallel"))]
        let derived: Vec<([f32; COARSE_LEN], [u8; FINE_INNER_PIXELS])> = {
            let mut resizer = Resizer::new();
            let mut coarse_rgb = [0u8; COARSE_LEN];
            fine_full_rgb
                .as_chunks::<FINE_RGB_LEN>()
                .0
                .iter()
                .map(|f_full| {
                    let mut coarse = [0.0f32; COARSE_LEN];
                    extract_coarse_from_fine_full(&mut resizer, f_full, &mut coarse_rgb, &mut coarse);
                    let mut inner_gray = [0u8; FINE_INNER_PIXELS];
                    extract_inner_gray_from_fine_full(f_full, &mut inner_gray);
                    (coarse, inner_gray)
                })
                .collect()
        };

        let mut coarse_inner = Vec::with_capacity(n * COARSE_LEN);
        let mut fine_inner_gray = Vec::with_capacity(n * FINE_INNER_PIXELS);
        for (coarse, gray) in derived {
            coarse_inner.extend_from_slice(&coarse);
            fine_inner_gray.extend_from_slice(&gray);
        }

        Self {
            cards,
            coarse_inner,
            fine_full_rgb,
            fine_inner_gray,
            id_to_idx,
        }
    }

    #[cfg(feature = "decode")]
    pub fn to_atlas_image(&self, cols: u32) -> RgbImage {
        let n = self.cards.len();
        if n == 0 {
            return RgbImage::new(0, 0, Vec::new());
        }
        let cols = cols.max(1).min(n as u32);
        let rows = (n as u32).div_ceil(cols);
        let atlas_w = cols * ATLAS_TILE_W;
        let atlas_h = rows * ATLAS_TILE_H;
        let atlas_stride = (atlas_w as usize) * 3;
        let mut data = vec![0u8; atlas_stride * (atlas_h as usize)];
        let fine_stride = (FINE_W as usize) * 3;

        for (idx, tmpl) in self.fine_full_rgb.as_chunks::<FINE_RGB_LEN>().0.iter().enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;
            let base_x = (col * ATLAS_TILE_W) as usize;
            let base_y = (row * ATLAS_TILE_H) as usize;

            for ty in 0..(ATLAS_TILE_H as usize) {
                let sy = ty.min((FINE_H as usize) - 1);
                let src_row = &tmpl[sy * fine_stride..(sy + 1) * fine_stride];
                let dst_off = (base_y + ty) * atlas_stride + base_x * 3;
                // Copy the 35px card row verbatim, then clamp-repeat the rightmost pixel to tile width.
                data[dst_off..dst_off + fine_stride].copy_from_slice(src_row);
                let edge_px = &src_row[fine_stride - 3..fine_stride];
                for tx in (FINE_W as usize)..(ATLAS_TILE_W as usize) {
                    let d = dst_off + tx * 3;
                    data[d..d + 3].copy_from_slice(edge_px);
                }
            }
        }

        RgbImage::new(atlas_w, atlas_h, data)
    }

    pub fn from_atlas_rgb(
        cards: Vec<CardAsset>,
        atlas_rgb: &RgbImage,
        cols: u32,
    ) -> Result<Self, DeckVisionError> {
        let n = cards.len();
        if n == 0 {
            return Ok(Self::from_fine_rgb(cards, Vec::new()));
        }
        let cols = cols.max(1);
        let rows = (n as u32).div_ceil(cols);
        let min_w = cols.min(n as u32) * ATLAS_TILE_W;
        let min_h = rows * ATLAS_TILE_H;
        if atlas_rgb.width < min_w || atlas_rgb.height < min_h {
            return Err(DeckVisionError::with_details(
                "asset_cache_invalid",
                "Template atlas dimensions are smaller than expected.",
                json!({
                    "width": atlas_rgb.width,
                    "height": atlas_rgb.height,
                    "expected_min_w": min_w,
                    "expected_min_h": min_h,
                }),
            ));
        }

        let atlas_stride = (atlas_rgb.width as usize) * 3;
        let fine_stride = (FINE_W as usize) * 3;
        let mut fine_full_rgb = vec![0u8; n * FINE_RGB_LEN];

        for idx in 0..n {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;
            let base_x = (col * ATLAS_TILE_W) as usize;
            let base_y = (row * ATLAS_TILE_H) as usize;
            let dst = &mut fine_full_rgb[idx * FINE_RGB_LEN..(idx + 1) * FINE_RGB_LEN];

            for sy in 0..(FINE_H as usize) {
                let src_off = (base_y + sy) * atlas_stride + base_x * 3;
                let dst_off = sy * fine_stride;
                dst[dst_off..dst_off + fine_stride]
                    .copy_from_slice(&atlas_rgb.data[src_off..src_off + fine_stride]);
            }
        }

        Ok(Self::from_fine_rgb(cards, fine_full_rgb))
    }

    pub fn from_atlas_rgba(
        meta_json: &[u8],
        atlas_rgba: &[u8],
        atlas_w: u32,
        atlas_h: u32,
        cols: u32,
    ) -> Result<Self, DeckVisionError> {
        let cards: Vec<CardAsset> = serde_json::from_slice(meta_json).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Corrupt template metadata JSON.",
                json!({ "cause": e.to_string() }),
            )
        })?;
        if cards.is_empty() {
            return Ok(Self::from_fine_rgb(cards, Vec::new()));
        }
        let atlas_rgb = rgba_to_rgb(atlas_w, atlas_h, atlas_rgba)?;
        Self::from_atlas_rgb(cards, &atlas_rgb, cols)
    }

    #[cfg(feature = "decode")]
    pub fn to_bytes(&self) -> Result<Vec<u8>, DeckVisionError> {
        let meta = serde_json::to_vec(&self.cards).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Failed to serialize template metadata.",
                json!({ "cause": e.to_string() }),
            )
        })?;
        let n = self.cards.len();
        let cols = if n == 0 {
            ATLAS_COLS
        } else {
            ATLAS_COLS.min(n as u32)
        };
        let jpeg_bytes = if n == 0 {
            Vec::new()
        } else {
            let atlas = self.to_atlas_image(cols);
            encode_jpeg_bytes(&atlas, ATLAS_JPEG_QUALITY)?
        };
        let meta_len = meta.len();
        let pad = (4 - (meta_len % 4)) % 4;
        let total = 24 + meta_len + pad + jpeg_bytes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(&(meta_len as u32).to_le_bytes());
        out.extend_from_slice(&cols.to_le_bytes());
        out.extend_from_slice(&(jpeg_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta);
        out.resize(out.len() + pad, 0);
        out.extend_from_slice(&jpeg_bytes);
        Ok(out)
    }

    #[cfg(feature = "decode")]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeckVisionError> {
        let err = |msg: &str| DeckVisionError::new("asset_cache_invalid", msg);
        if bytes.len() < 24 || &bytes[0..4] != INDEX_MAGIC {
            return Err(err("Template index magic mismatch."));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().map_err(|_| err("Corrupt header."))?);
        if version != INDEX_VERSION {
            return Err(err("Template index version mismatch."));
        }
        let n = u32::from_le_bytes(bytes[8..12].try_into().map_err(|_| err("Corrupt header."))?) as usize;
        let meta_len =
            u32::from_le_bytes(bytes[12..16].try_into().map_err(|_| err("Corrupt header."))?) as usize;
        let cols = u32::from_le_bytes(bytes[16..20].try_into().map_err(|_| err("Corrupt header."))?);
        let jpeg_len =
            u32::from_le_bytes(bytes[20..24].try_into().map_err(|_| err("Corrupt header."))?) as usize;

        let pad = (4 - (meta_len % 4)) % 4;
        let meta_end = 24usize.checked_add(meta_len).ok_or_else(|| err("Corrupt header."))?;
        let data_start = meta_end.checked_add(pad).ok_or_else(|| err("Corrupt header."))?;
        let expected_len = data_start.checked_add(jpeg_len).ok_or_else(|| err("Corrupt header."))?;
        if bytes.len() != expected_len {
            return Err(err("Template index payload length mismatch."));
        }

        let cards: Vec<CardAsset> = serde_json::from_slice(&bytes[24..meta_end])
            .map_err(|_| err("Corrupt template metadata JSON."))?;
        if cards.len() != n {
            return Err(err("Card count mismatch in template index."));
        }
        if n == 0 {
            if jpeg_len != 0 {
                return Err(err("Unexpected atlas bytes for empty template index."));
            }
            return Ok(Self::from_fine_rgb(cards, Vec::new()));
        }

        let atlas = decode_image_bytes(&bytes[data_start..expected_len])?;
        Self::from_atlas_rgb(cards, &atlas, cols)
    }

    #[cfg(feature = "decode")]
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

    fn make_test_card(i: u32) -> (CardAsset, RgbImage) {
        let card = CardAsset {
            id: 1101 + i as i64,
            share_id: (1 + i) as u16,
            kind: CardKind::Character,
            name: format!("Ganyu {i}"),
            english_name: format!("Ganyu {i}"),
            card_face: format!("Ganyu_{i}"),
            image_path: String::new(),
        };
        let mut pixels = vec![0u8; 70 * 120 * 3];
        for y in 0..120u32 {
            for x in 0..70u32 {
                let off = ((y * 70 + x) * 3) as usize;
                pixels[off] = ((x * 3 + i * 29) % 240) as u8;
                pixels[off + 1] = ((y * 2 + i * 47) % 240) as u8;
                pixels[off + 2] = (((x + y) * 2 + i * 71) % 240) as u8;
            }
        }
        (card, RgbImage::new(70, 120, pixels))
    }

    #[test]
    fn binary_index_round_trip() {
        let specs = vec![make_test_card(0), make_test_card(1)];
        let index = TemplateIndex::build_from_images(&specs);
        let bytes = index.to_bytes().unwrap();
        let loaded = TemplateIndex::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.cards, index.cards);
        assert_eq!(loaded.fine_inner_gray.len(), 2 * FINE_INNER_PIXELS);
        assert_eq!(loaded.card_by_id(1101).unwrap().name, "Ganyu 0");

        let dot: f32 = loaded.coarse_inner[..COARSE_LEN]
            .iter()
            .zip(&index.coarse_inner[..COARSE_LEN])
            .map(|(a, b)| a * b)
            .sum();
        assert!(dot > 0.99, "expected coarse cosine > 0.99, got {dot}");

        let mean_l1 = loaded
            .fine_full_rgb
            .iter()
            .zip(&index.fine_full_rgb)
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as f64)
            .sum::<f64>()
            / (index.fine_full_rgb.len() as f64);
        assert!(mean_l1 <= 3.0, "expected mean L1 <= 3.0, got {mean_l1}");
    }

    #[test]
    fn from_atlas_rgba_parity() {
        let specs = vec![make_test_card(0), make_test_card(1), make_test_card(2)];
        let index = TemplateIndex::build_from_images(&specs);
        let bytes = index.to_bytes().unwrap();
        let loaded_bytes = TemplateIndex::from_bytes(&bytes).unwrap();

        let meta_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let pad = (4 - (meta_len % 4)) % 4;
        let cols = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let data_start = 24 + meta_len + pad;
        let atlas_rgb = decode_image_bytes(&bytes[data_start..]).unwrap();
        let mut atlas_rgba = Vec::with_capacity((atlas_rgb.width * atlas_rgb.height * 4) as usize);
        for px in atlas_rgb.data.as_chunks::<3>().0 {
            atlas_rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }

        let loaded_rgba = TemplateIndex::from_atlas_rgba(
            &bytes[24..24 + meta_len],
            &atlas_rgba,
            atlas_rgb.width,
            atlas_rgb.height,
            cols,
        )
        .unwrap();

        assert_eq!(loaded_rgba.cards, loaded_bytes.cards);
        assert_eq!(loaded_rgba.fine_full_rgb, loaded_bytes.fine_full_rgb);
        assert_eq!(loaded_rgba.fine_inner_gray, loaded_bytes.fine_inner_gray);
        assert_eq!(loaded_rgba.coarse_inner, loaded_bytes.coarse_inner);
    }
}
