use fast_image_resize::{FilterType, ResizeAlg, Resizer};

use crate::detect::CardCandidate;
use crate::image_io::{RgbImage, resize_rgb_cropped_into};
use crate::index::{
    COARSE_LEN, CardKind, FINE_H, FINE_INNER_PIXELS, FINE_INNER_RGB_LEN, FINE_INNER_X0,
    FINE_INNER_X1, FINE_INNER_Y0, FINE_INNER_Y1, FINE_RGB_LEN, FINE_W, TemplateIndex,
    extract_coarse_from_fine_full, extract_inner_gray_from_fine_full,
};

const COARSE_TOP_K: usize = 16;
const CROP_MARGINS: [f64; 4] = [0.0, 0.02, 0.05, 0.08];

#[derive(Debug, Clone, Copy)]
pub struct MatchResult {
    pub candidate: CardCandidate,
    pub card_idx: usize,
    pub second_card_idx: usize,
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
            fine_inner_gray: vec![0; FINE_INNER_PIXELS],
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
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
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

/// Sum of absolute differences over equal-length byte slices, chunked for SIMD auto-vectorization.
#[inline]
pub fn sum_abs_diff_u8(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    let mut total = 0u64;
    for (ca, cb) in a.chunks(256).zip(b.chunks(256)) {
        let mut partial = 0u32;
        for (&x, &y) in ca.iter().zip(cb.iter()) {
            partial += (x as i32 - y as i32).unsigned_abs();
        }
        total += partial as u64;
    }
    total
}

/// Computes full-template RGB SAD and inner-region RGB SAD in a single pass over `b_full`.
#[inline]
fn full_and_inner_rgb_sad(a_full: &[u8], b_full: &[u8]) -> (u64, u64) {
    debug_assert_eq!(a_full.len(), FINE_RGB_LEN);
    debug_assert_eq!(b_full.len(), FINE_RGB_LEN);
    let stride = (FINE_W as usize) * 3;
    let x_start = FINE_INNER_X0 * 3;
    let x_end = FINE_INNER_X1 * 3;

    let top_bytes = FINE_INNER_Y0 * stride;
    let bot_bytes = FINE_INNER_Y1 * stride;

    let mut border_sad = sum_abs_diff_u8(&a_full[..top_bytes], &b_full[..top_bytes]);
    let mut inner_sad = 0u64;

    for y in FINE_INNER_Y0..FINE_INNER_Y1 {
        let row_off = y * stride;
        let ra = &a_full[row_off..row_off + stride];
        let rb = &b_full[row_off..row_off + stride];

        let mut row_border = 0u32;
        for (&x, &y) in ra[..x_start].iter().zip(rb[..x_start].iter()) {
            row_border += (x as i32 - y as i32).unsigned_abs();
        }
        let mut row_inner = 0u32;
        for (&x, &y) in ra[x_start..x_end].iter().zip(rb[x_start..x_end].iter()) {
            row_inner += (x as i32 - y as i32).unsigned_abs();
        }
        for (&x, &y) in ra[x_end..].iter().zip(rb[x_end..].iter()) {
            row_border += (x as i32 - y as i32).unsigned_abs();
        }
        border_sad += row_border as u64;
        inner_sad += row_inner as u64;
    }

    border_sad += sum_abs_diff_u8(&a_full[bot_bytes..], &b_full[bot_bytes..]);
    (border_sad + inner_sad, inner_sad)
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

    let (_, _, cw, ch) = crop_rect;
    if cw < 4 || ch < 4 {
        return None;
    }

    // 1. Single resize of candidate crop to 35x60 fine template, then derive 8x14 coarse descriptor.
    resize_rgb_cropped_into(
        &mut scratch.resizer,
        image,
        crop_rect,
        (FINE_W, FINE_H),
        &mut scratch.fine_full,
        ResizeAlg::Convolution(FilterType::Bilinear),
    );
    extract_coarse_from_fine_full(
        &mut scratch.resizer,
        &scratch.fine_full,
        &mut scratch.coarse_rgb,
        &mut scratch.coarse_vec,
    );

    // Stage 1: scan all cards in L2-cache-resident coarse_inner.
    scratch.coarse_scores.clear();
    for (idx, tmpl) in index
        .coarse_inner
        .as_chunks::<COARSE_LEN>()
        .0
        .iter()
        .enumerate()
    {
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
    extract_inner_gray_from_fine_full(&scratch.fine_full, &mut scratch.fine_inner_gray);
    let inv_full_denom = 1.0f32 / ((FINE_RGB_LEN as f32) * 255.0);
    let inv_inner_rgb_denom = 1.0f32 / ((FINE_INNER_RGB_LEN as f32) * 255.0);
    let inv_inner_gray_denom = 1.0f32 / ((FINE_INNER_PIXELS as f32) * 255.0);

    let mut best_score = -1.0f32;
    let mut second_score = -1.0f32;
    let mut best_idx = 0usize;
    let mut second_idx = 0usize;

    for &(coarse_zncc, card_idx) in &scratch.coarse_scores[..k] {
        let rgb_off = card_idx * FINE_RGB_LEN;
        let gray_off = card_idx * FINE_INNER_PIXELS;
        let tmpl_full = &index.fine_full_rgb[rgb_off..rgb_off + FINE_RGB_LEN];
        let tmpl_gray = &index.fine_inner_gray[gray_off..gray_off + FINE_INNER_PIXELS];

        let (full_sad, inner_sad) = full_and_inner_rgb_sad(&scratch.fine_full, tmpl_full);
        let gray_sad = sum_abs_diff_u8(&scratch.fine_inner_gray, tmpl_gray);

        let inner_l1 = 1.0f32 - (inner_sad as f32) * inv_inner_rgb_denom;
        let full_l1 = 1.0f32 - (full_sad as f32) * inv_full_denom;
        let gray_l1 = 1.0f32 - (gray_sad as f32) * inv_inner_gray_denom;
        let zncc = coarse_zncc.clamp(0.0, 1.0);

        let score = inner_l1 * 0.45 + full_l1 * 0.25 + gray_l1 * 0.20 + zncc * 0.10;
        if score > best_score {
            second_score = best_score;
            second_idx = best_idx;
            best_score = score;
            best_idx = card_idx;
        } else if score > second_score {
            second_score = score;
            second_idx = card_idx;
        }
    }

    if n == 1 {
        second_score = best_score;
        second_idx = best_idx;
    }
    let margin = best_score - second_score;
    if best_score < 0.58 || margin < 0.015 {
        return None;
    }

    let kind = index.cards[best_idx].kind;
    Some(MatchResult {
        candidate,
        card_idx: best_idx,
        second_card_idx: second_idx,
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

    for &margin in &CROP_MARGINS {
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
            let early_exit = res.score >= 0.86 && res.margin >= 0.05;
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
