use fast_image_resize::{FilterType, ResizeAlg, Resizer};

use crate::detect::CardCandidate;
use crate::image_io::{RgbImage, resize_rgb_cropped_into, resize_rgb_into, rgb_to_gray_bt601};
use crate::index::{
    COARSE_H, COARSE_LEN, COARSE_W, CardAsset, CardKind, FINE_GRAY_LEN, FINE_H, FINE_RGB_LEN,
    FINE_W, INNER_MARGIN, TemplateIndex, compute_inner_crop_bounds, normalize_coarse_descriptor,
};

const COARSE_TOP_K: usize = 16;
const CROP_MARGINS: [f64; 4] = [0.0, 0.02, 0.05, 0.08];

#[derive(Debug, Clone)]
pub struct MatchResult {
    pub candidate: CardCandidate,
    pub card_idx: usize,
    pub card: CardAsset,
    pub score: f32,
    pub margin: f32,
    pub second_score: f32,
    pub kind: CardKind,
}

pub struct MatchScratch {
    pub resizer: Resizer,
    pub coarse_vec: [f32; COARSE_LEN],
    pub coarse_rgb: [u8; COARSE_LEN],
    pub fine_full: Vec<u8>,
    pub fine_inner: Vec<u8>,
    pub fine_inner_gray: Vec<u8>,
    pub coarse_scores: Vec<(f32, usize)>,
}

impl MatchScratch {
    pub fn new() -> Self {
        Self {
            resizer: Resizer::new(),
            coarse_vec: [0.0; COARSE_LEN],
            coarse_rgb: [0; COARSE_LEN],
            fine_full: vec![0; FINE_RGB_LEN],
            fine_inner: vec![0; FINE_RGB_LEN],
            fine_inner_gray: vec![0; FINE_GRAY_LEN],
            coarse_scores: Vec::with_capacity(1024),
        }
    }
}

impl Default for MatchScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// 8-wide unrolled dot product for auto-vectorization to NEON/AVX2 FMA.
#[inline]
pub fn dot_336(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), COARSE_LEN);
    debug_assert_eq!(b.len(), COARSE_LEN);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
        s4 += ca[4] * cb[4];
        s5 += ca[5] * cb[5];
        s6 += ca[6] * cb[6];
        s7 += ca[7] * cb[7];
    }
    (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7)
}

/// Sum of absolute differences over equal-length byte slices, chunked for SIMD auto-vectorization (uabdl / psadbw).
#[inline]
pub fn sum_abs_diff_u8(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    let mut total = 0u64;
    // Process in 256-byte chunks so intermediate u16/u32 sums never overflow and stay in vector registers.
    for (ca, cb) in a.chunks(256).zip(b.chunks(256)) {
        let mut partial = 0u32;
        for (&x, &y) in ca.iter().zip(cb.iter()) {
            partial += (x as i32 - y as i32).unsigned_abs();
        }
        total += partial as u64;
    }
    total
}

#[inline]
fn padded_crop_bounds(image: &RgbImage, candidate: CardCandidate) -> Option<(u32, u32, u32, u32)> {
    let img_w = image.width as i32;
    let img_h = image.height as i32;
    let pad_x = ((candidate.w as f64) * 0.03) as i32;
    let pad_y = ((candidate.h as f64) * 0.03) as i32;
    let x0 = (candidate.x - pad_x).max(0);
    let y0 = (candidate.y - pad_y).max(0);
    let x1 = (candidate.x + candidate.w + pad_x).min(img_w);
    let y1 = (candidate.y + candidate.h + pad_y).min(img_h);
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
    }
}

pub fn match_candidate_variant(
    image: &RgbImage,
    candidate: CardCandidate,
    crop_rect: (u32, u32, u32, u32),
    index: &TemplateIndex,
    scratch: &mut MatchScratch,
) -> Option<MatchResult> {
    let n = index.cards.len();
    if n == 0 {
        return None;
    }

    let (cx, cy, cw, ch) = crop_rect;
    if cw < 4 || ch < 4 {
        return None;
    }

    let alg = ResizeAlg::Convolution(FilterType::Bilinear);

    // 1. Compute inner crop and extract Stage 1 coarse descriptor (8x14x3 = 336 f32).
    let (ix_off, iy_off, iw, ih) = compute_inner_crop_bounds(cw, ch, INNER_MARGIN);
    let inner_x = cx + ix_off;
    let inner_y = cy + iy_off;

    resize_rgb_cropped_into(
        &mut scratch.resizer,
        image,
        inner_x,
        inner_y,
        iw,
        ih,
        FINE_W,
        FINE_H,
        &mut scratch.fine_inner,
        alg,
    );
    resize_rgb_into(
        &mut scratch.resizer,
        &scratch.fine_inner,
        FINE_W,
        FINE_H,
        COARSE_W,
        COARSE_H,
        &mut scratch.coarse_rgb,
        alg,
    );
    normalize_coarse_descriptor(&scratch.coarse_rgb, &mut scratch.coarse_vec);

    // Stage 1: scan all cards in L2-cache-resident coarse_inner.
    scratch.coarse_scores.clear();
    for (idx, tmpl) in index.coarse_inner.chunks_exact(COARSE_LEN).enumerate() {
        let sim = dot_336(&scratch.coarse_vec, tmpl);
        scratch.coarse_scores.push((sim, idx));
    }

    let k = COARSE_TOP_K.min(n);
    if k < n {
        scratch.coarse_scores.select_nth_unstable_by(k - 1, |a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    // 2. Stage 2: Fine verification on Top-K only.
    resize_rgb_cropped_into(
        &mut scratch.resizer,
        image,
        cx,
        cy,
        cw,
        ch,
        FINE_W,
        FINE_H,
        &mut scratch.fine_full,
        alg,
    );
    rgb_to_gray_bt601(&scratch.fine_inner, &mut scratch.fine_inner_gray);

    let inv_rgb_denom = 1.0f32 / ((FINE_RGB_LEN as f32) * 255.0);
    let inv_gray_denom = 1.0f32 / ((FINE_GRAY_LEN as f32) * 255.0);

    let mut best_score = -1.0f32;
    let mut second_score = -1.0f32;
    let mut best_idx = 0usize;

    for &(coarse_zncc, card_idx) in &scratch.coarse_scores[..k] {
        let rgb_off = card_idx * FINE_RGB_LEN;
        let gray_off = card_idx * FINE_GRAY_LEN;

        let inner_sad = sum_abs_diff_u8(
            &scratch.fine_inner,
            &index.fine_inner_rgb[rgb_off..rgb_off + FINE_RGB_LEN],
        );
        let full_sad = sum_abs_diff_u8(
            &scratch.fine_full,
            &index.fine_full_rgb[rgb_off..rgb_off + FINE_RGB_LEN],
        );
        let gray_sad = sum_abs_diff_u8(
            &scratch.fine_inner_gray,
            &index.fine_inner_gray[gray_off..gray_off + FINE_GRAY_LEN],
        );

        let inner_l1 = 1.0f32 - (inner_sad as f32) * inv_rgb_denom;
        let full_l1 = 1.0f32 - (full_sad as f32) * inv_rgb_denom;
        let gray_l1 = 1.0f32 - (gray_sad as f32) * inv_gray_denom;
        let zncc = coarse_zncc.clamp(0.0, 1.0);

        let score = inner_l1 * 0.45 + full_l1 * 0.25 + gray_l1 * 0.20 + zncc * 0.10;
        if score > best_score {
            second_score = best_score;
            best_score = score;
            best_idx = card_idx;
        } else if score > second_score {
            second_score = score;
        }
    }

    if n == 1 {
        second_score = best_score;
    }
    let margin = best_score - second_score;
    if best_score < 0.58 || margin < 0.015 {
        return None;
    }

    let card = index.cards[best_idx].clone();
    let kind = card.kind;
    Some(MatchResult {
        candidate,
        card_idx: best_idx,
        card,
        score: best_score,
        margin,
        second_score,
        kind,
    })
}

pub fn match_candidate(
    image: &RgbImage,
    candidate: CardCandidate,
    index: &TemplateIndex,
    scratch: &mut MatchScratch,
) -> Option<MatchResult> {
    let (bx, by, bw, bh) = padded_crop_bounds(image, candidate)?;
    let mut best: Option<MatchResult> = None;

    for (i, &margin) in CROP_MARGINS.iter().enumerate() {
        let crop_rect = if margin == 0.0 {
            (bx, by, bw, bh)
        } else {
            let mx0 = ((bw as f64) * margin) as u32;
            let mx1 = ((bw as f64) * (1.0 - margin)) as u32;
            let my0 = ((bh as f64) * margin) as u32;
            let my1 = ((bh as f64) * (1.0 - margin)) as u32;
            if mx1 <= mx0 || my1 <= my0 {
                continue;
            }
            (bx + mx0, by + my0, mx1 - mx0, my1 - my0)
        };

        if let Some(res) = match_candidate_variant(image, candidate, crop_rect, index, scratch) {
            let early_exit = i == 0 && res.score >= 0.86 && res.margin >= 0.05;
            if best.as_ref().is_none_or(|b| res.score > b.score) {
                best = Some(res);
            }
            if early_exit {
                return best;
            }
        }
    }

    best
}
