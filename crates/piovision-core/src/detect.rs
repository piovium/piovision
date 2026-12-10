use fast_image_resize::{FilterType, ResizeAlg, Resizer};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::image_io::{RgbImage, resize_rgb_into, rgb_to_gray_bt601};

pub const CARD_ASPECT: f64 = 7.0 / 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateSource {
    Blob,
    Contour,
    Grid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardCandidate {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub source: CandidateSource,
}

impl CardCandidate {
    #[inline]
    pub fn area(self) -> i64 {
        (self.w as i64) * (self.h as i64)
    }

    #[inline]
    pub fn cx(self) -> f64 {
        self.x as f64 + self.w as f64 * 0.5
    }

    #[inline]
    pub fn cy(self) -> f64 {
        self.y as f64 + self.h as f64 * 0.5
    }

    #[inline]
    pub fn as_xyxy(self) -> (i32, i32, i32, i32) {
        (self.x, self.y, self.x + self.w, self.y + self.h)
    }
}

#[inline]
pub fn iou(a: CardCandidate, b: CardCandidate) -> f64 {
    let (ax0, ay0, ax1, ay1) = a.as_xyxy();
    let (bx0, by0, bx1, by1) = b.as_xyxy();
    let ix0 = ax0.max(bx0);
    let iy0 = ay0.max(by0);
    let ix1 = ax1.min(bx1);
    let iy1 = ay1.min(by1);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = ((ix1 - ix0) as i64 * (iy1 - iy0) as i64) as f64;
    let union = (a.area() + b.area()) as f64 - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[inline]
pub fn center_inside(a: CardCandidate, b: CardCandidate) -> bool {
    let (bx0, by0, bx1, by1) = b.as_xyxy();
    let cx = a.cx();
    let cy = a.cy();
    (bx0 as f64) <= cx
        && cx <= (bx1 as f64)
        && (by0 as f64) <= cy
        && cy <= (by1 as f64)
        && (b.area() as f64) >= (a.area() as f64) * 1.15
}

#[inline]
fn candidate_priority(c: CardCandidate) -> (i32, i64, i64) {
    let aspect = (c.w as f64) / (c.h as f64);
    let source_bonus = if c.source == CandidateSource::Grid { 1 } else { 0 };
    let aspect_score = (-(aspect - CARD_ASPECT).abs() * 1_000_000.0).round() as i64;
    (source_bonus, aspect_score, c.area())
}

pub fn non_max_suppression(candidates: &[CardCandidate], iou_threshold: f64) -> Vec<CardCandidate> {
    let mut ordered = candidates.to_vec();
    ordered.sort_by(|a, b| candidate_priority(*b).cmp(&candidate_priority(*a)));

    let mut kept: Vec<CardCandidate> = Vec::with_capacity(ordered.len().min(128));
    for cand in ordered {
        let suppressed = kept
            .iter()
            .any(|other| iou(cand, *other) > iou_threshold || center_inside(cand, *other));
        if !suppressed {
            kept.push(cand);
        }
    }
    kept.sort_by_key(|c| (c.y, c.x));
    kept
}

#[inline]
fn is_card_shape(w: i32, h: i32, min_h: i32, max_h: i32) -> bool {
    if h < min_h || h > max_h || w < 24 {
        return false;
    }
    let aspect = (w as f64) / (h as f64);
    (0.42..=0.78).contains(&aspect)
}

#[inline]
fn make_scaled_candidate(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    scale_back: f64,
    source: CandidateSource,
    orig_w: i32,
    orig_h: i32,
) -> Option<CardCandidate> {
    let sx = ((x as f64) * scale_back).round() as i32;
    let sy = ((y as f64) * scale_back).round() as i32;
    let sw = ((w as f64) * scale_back).round() as i32;
    let sh = ((h as f64) * scale_back).round() as i32;
    if sw <= 0 || sh <= 0 {
        return None;
    }
    let sx = sx.clamp(0, orig_w.saturating_sub(1));
    let sy = sy.clamp(0, orig_h.saturating_sub(1));
    let sw = sw.min(orig_w - sx);
    let sh = sh.min(orig_h - sy);
    if sw <= 0 || sh <= 0 {
        return None;
    }
    Some(CardCandidate {
        x: sx,
        y: sy,
        w: sw,
        h: sh,
        source,
    })
}

#[derive(Clone, Copy)]
struct Run {
    y: u16,
    x0: u16,
    x1: u16,
}

#[inline]
fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

#[inline]
fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
    let mut ra = dsu_find(parent, a);
    let mut rb = dsu_find(parent, b);
    if ra == rb {
        return;
    }
    if ra > rb {
        std::mem::swap(&mut ra, &mut rb);
    }
    parent[rb as usize] = ra;
}

struct ComponentBox {
    min_x: u16,
    min_y: u16,
    max_x: u16,
    max_y: u16,
    count: u32,
}

/// Ultra-fast scanline Run-Length Encoded connected-components bounding box extractor.
/// Avoids allocating/scanning a full W*H label array.
fn extract_cc_boxes(mask: &[u8], w: usize, h: usize, connectivity_8: bool) -> Vec<(i32, i32, i32, i32)> {
    debug_assert_eq!(mask.len(), w * h);
    let mut runs = Vec::<Run>::with_capacity(4096);
    let mut parent = Vec::<u32>::with_capacity(4096);
    let mut prev_start = 0usize;
    let mut prev_end = 0usize;
    let pad = u16::from(connectivity_8);

    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let curr_start = runs.len();
        let mut x = 0usize;
        while x < w {
            // Fast skip zeros via slice position/chunks if sparse, or simple loop (auto-vectorizable).
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let start = x;
            x += 1;
            while x < w && row[x] != 0 {
                x += 1;
            }
            let idx = runs.len() as u32;
            runs.push(Run {
                y: y as u16,
                x0: start as u16,
                x1: (x - 1) as u16,
            });
            parent.push(idx);
        }
        let curr_end = runs.len();

        // Two-pointer overlap sweep between previous row's runs and current row's runs.
        let mut i = prev_start;
        let mut j = curr_start;
        while i < prev_end && j < curr_end {
            let pr = runs[i];
            let cr = runs[j];
            if pr.x1.saturating_add(pad) < cr.x0 {
                i += 1;
            } else if cr.x1.saturating_add(pad) < pr.x0 {
                j += 1;
            } else {
                dsu_union(&mut parent, i as u32, j as u32);
                if pr.x1 < cr.x1 {
                    i += 1;
                } else if cr.x1 < pr.x1 {
                    j += 1;
                } else {
                    if connectivity_8 {
                        if i + 1 < prev_end && runs[i + 1].x0 <= cr.x1.saturating_add(1) {
                            dsu_union(&mut parent, (i + 1) as u32, j as u32);
                        }
                        if j + 1 < curr_end && runs[j + 1].x0 <= pr.x1.saturating_add(1) {
                            dsu_union(&mut parent, i as u32, (j + 1) as u32);
                        }
                    }
                    i += 1;
                    j += 1;
                }
            }
        }

        prev_start = curr_start;
        prev_end = curr_end;
    }

    if runs.is_empty() {
        return Vec::new();
    }

    // Flatten DSU in one forward pass (parent[k] <= k always holds).
    for i in 0..parent.len() {
        let p = parent[i];
        parent[i] = parent[p as usize];
    }

    let mut boxes: Vec<ComponentBox> = Vec::with_capacity(runs.len());
    boxes.resize_with(runs.len(), || ComponentBox {
        min_x: u16::MAX,
        min_y: u16::MAX,
        max_x: 0,
        max_y: 0,
        count: 0,
    });

    for (idx, r) in runs.iter().enumerate() {
        let root = parent[idx] as usize;
        let b = &mut boxes[root];
        b.min_x = b.min_x.min(r.x0);
        b.max_x = b.max_x.max(r.x1);
        b.min_y = b.min_y.min(r.y);
        b.max_y = b.max_y.max(r.y);
        b.count += (r.x1 - r.x0) as u32 + 1;
    }

    let mut rects = Vec::with_capacity(256);
    for b in boxes {
        if b.count >= 40 && b.max_x >= b.min_x && b.max_y >= b.min_y {
            let rw = (b.max_x - b.min_x) as i32 + 1;
            let rh = (b.max_y - b.min_y) as i32 + 1;
            rects.push((b.min_x as i32, b.min_y as i32, rw, rh));
        }
    }
    rects
}

fn dilate_3x3(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let a = if x > 0 { src[row + x - 1] } else { 0 };
            let b = src[row + x];
            let c = if x + 1 < w { src[row + x + 1] } else { 0 };
            tmp[row + x] = a | b | c;
        }
    }
    for y in 0..h {
        let row = y * w;
        let up = if y > 0 { (y - 1) * w } else { row };
        let dn = if y + 1 < h { (y + 1) * w } else { row };
        for x in 0..w {
            dst[row + x] = tmp[up + x] | tmp[row + x] | tmp[dn + x];
        }
    }
    dst
}

fn erode_3x3(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let a = if x > 0 { src[row + x - 1] } else { 0 };
            let b = src[row + x];
            let c = if x + 1 < w { src[row + x + 1] } else { 0 };
            tmp[row + x] = a & b & c;
        }
    }
    for y in 0..h {
        let row = y * w;
        let up = if y > 0 { (y - 1) * w } else { row };
        let dn = if y + 1 < h { (y + 1) * w } else { row };
        for x in 0..w {
            dst[row + x] = tmp[up + x] & tmp[row + x] & tmp[dn + x];
        }
    }
    dst
}

fn morph_close_3x3(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let dilated = dilate_3x3(src, w, h);
    erode_3x3(&dilated, w, h)
}

fn estimate_dominant_canvas_rgb(rgb: &[u8]) -> [u8; 3] {
    let mut neutral_hist = [0u32; 4096];
    let mut all_hist = [0u32; 4096];
    let mut neutral_total = 0u32;

    for px in rgb.chunks_exact(6) {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let idx = (((r >> 4) as usize) << 8) | (((g >> 4) as usize) << 4) | ((b >> 4) as usize);
        all_hist[idx] += 1;
        if max_c >= 165 && (max_c - min_c) <= 32 {
            neutral_hist[idx] += 1;
            neutral_total += 1;
        }
    }

    let idx = if neutral_total >= 50 {
        neutral_hist
            .iter()
            .enumerate()
            .max_by_key(|&(_, &c)| c)
            .map(|(i, _)| i)
            .unwrap_or(0xFFF)
    } else {
        all_hist
            .iter()
            .enumerate()
            .max_by_key(|&(_, &c)| c)
            .map(|(i, _)| i)
            .unwrap_or(0xFFF)
    };
    [
        (((idx >> 8) & 0xF) as u8) * 16 + 8,
        (((idx >> 4) & 0xF) as u8) * 16 + 8,
        ((idx & 0xF) as u8) * 16 + 8,
    ]
}

fn build_sobel_mask(gray: &[u8], w: usize, h: usize, grad_thresh: i32) -> Vec<u8> {
    let mut mask = vec![0u8; w * h];
    if w < 3 || h < 3 {
        return mask;
    }
    for y in 1..h - 1 {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;
        for x in 1..w - 1 {
            let p00 = gray[r0 + x - 1] as i32;
            let p01 = gray[r0 + x] as i32;
            let p02 = gray[r0 + x + 1] as i32;
            let p10 = gray[r1 + x - 1] as i32;
            let p12 = gray[r1 + x + 1] as i32;
            let p20 = gray[r2 + x - 1] as i32;
            let p21 = gray[r2 + x] as i32;
            let p22 = gray[r2 + x + 1] as i32;

            let gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
            let gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
            if gx.abs() + gy.abs() >= grad_thresh {
                mask[r1 + x] = 1;
            }
        }
    }
    mask
}

fn collect_filtered_boxes(
    rects: Vec<(i32, i32, i32, i32)>,
    scale_back: f64,
    source: CandidateSource,
    orig_w: i32,
    orig_h: i32,
    min_h: i32,
    max_h: i32,
    out: &mut Vec<CardCandidate>,
) {
    for (x, y, w, h) in rects {
        if let Some(cand) = make_scaled_candidate(x, y, w, h, scale_back, source, orig_w, orig_h)
            && is_card_shape(cand.w, cand.h, min_h, max_h)
        {
            out.push(cand);
        }
    }
}

fn prepare_working_image(image: &RgbImage, target_pixels: f64) -> (RgbImage, f64) {
    let total_pixels = (image.width as f64) * (image.height as f64);
    let scale = (target_pixels / total_pixels.max(1.0)).sqrt().min(1.0);
    if scale >= 0.96 {
        return (image.clone(), 1.0);
    }
    let dw = ((image.width as f64) * scale).round().max(1.0) as u32;
    let dh = ((image.height as f64) * scale).round().max(1.0) as u32;
    let mut resizer = Resizer::new();
    let mut data = vec![0u8; (dw as usize) * (dh as usize) * 3];
    resize_rgb_into(
        &mut resizer,
        &image.data,
        image.width,
        image.height,
        dw,
        dh,
        &mut data,
        ResizeAlg::Convolution(FilterType::Box),
    );
    let actual_scale_back = (image.width as f64) / (dw as f64);
    (RgbImage::new(dw, dh, data), actual_scale_back)
}

pub fn detect_card_candidates_fast(image: &RgbImage) -> Vec<CardCandidate> {
    let orig_w = image.width as i32;
    let orig_h = image.height as i32;
    let min_h = 42.max(((orig_h as f64) * 0.035) as i32);
    let max_h = ((orig_h as f64) * 0.55) as i32;

    let (work, scale_back) = prepare_working_image(image, 520_000.0);
    let w = work.width as usize;
    let h = work.height as usize;
    let n_px = w * h;

    let bg = estimate_dominant_canvas_rgb(&work.data);
    let bg_luma = (77 * (bg[0] as i32) + 150 * (bg[1] as i32) + 29 * (bg[2] as i32) + 128) >> 8;
    let mut non_white = vec![0u8; n_px];
    let mut bg_luma_diff = vec![0u8; n_px];
    let mut sat_mask = vec![0u8; n_px];
    let mut gray = vec![0u8; n_px];

    for (i, px) in work.data.chunks_exact(3).enumerate() {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let chroma = max_c - min_c;
        let luma = ((77 * (r as u32) + 150 * (g as u32) + 29 * (b as u32) + 128) >> 8) as u8;
        gray[i] = luma;

        if max_c <= 238 || chroma >= 24 {
            non_white[i] = 1;
        }
        if (luma as i32 - bg_luma).abs() >= 26 {
            bg_luma_diff[i] = 1;
        }
        if max_c > 0 && ((chroma as u32) * 255 / (max_c as u32)) >= 35 {
            sat_mask[i] = 1;
        }
    }

    let edges = build_sobel_mask(&gray, w, h, 110);
    let edges_dil = if w >= 520 {
        Some(dilate_3x3(&edges, w, h))
    } else {
        None
    };

    let mut tasks: Vec<(&[u8], bool, CandidateSource)> = vec![
        (&non_white, false, CandidateSource::Blob),
        (&bg_luma_diff, false, CandidateSource::Blob),
        (&sat_mask, false, CandidateSource::Blob),
        (&edges, true, CandidateSource::Contour),
    ];
    if let Some(ref ed) = edges_dil {
        tasks.push((ed, true, CandidateSource::Contour));
    }

    #[cfg(feature = "parallel")]
    let per_mask: Vec<(CandidateSource, Vec<(i32, i32, i32, i32)>)> = tasks
        .into_par_iter()
        .map(|(mask, conn8, src)| (src, extract_cc_boxes(mask, w, h, conn8)))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let per_mask: Vec<(CandidateSource, Vec<(i32, i32, i32, i32)>)> = tasks
        .into_iter()
        .map(|(mask, conn8, src)| (src, extract_cc_boxes(mask, w, h, conn8)))
        .collect();

    let mut candidates = Vec::with_capacity(256);
    for (src, rects) in per_mask {
        collect_filtered_boxes(
            rects,
            scale_back,
            src,
            orig_w,
            orig_h,
            min_h,
            max_h,
            &mut candidates,
        );
    }

    non_max_suppression(&candidates, 0.45)
}

pub fn detect_card_candidates_fallback(image: &RgbImage) -> Vec<CardCandidate> {
    let orig_w = image.width as i32;
    let orig_h = image.height as i32;
    let min_h = 42.max(((orig_h as f64) * 0.035) as i32);
    let max_h = ((orig_h as f64) * 0.55) as i32;

    let mut candidates = detect_card_candidates_fast(image);
    let (work, scale_back) = prepare_working_image(image, 650_000.0);
    let w = work.width as usize;
    let h = work.height as usize;

    let mut sat_mask = vec![0u8; w * h];
    let mut val_mask = vec![0u8; w * h];
    let mut gray = vec![0u8; w * h];
    for (i, px) in work.data.chunks_exact(3).enumerate() {
        let max_c = px[0].max(px[1]).max(px[2]);
        let min_c = px[0].min(px[1]).min(px[2]);
        if max_c > 0 && ((max_c - min_c) as u32 * 255 / (max_c as u32)) >= 35 {
            sat_mask[i] = 1;
        }
        if max_c <= 235 {
            val_mask[i] = 1;
        }
        gray[i] = ((77 * (px[0] as u32) + 150 * (px[1] as u32) + 29 * (px[2] as u32) + 128) >> 8) as u8;
    }

    let sat_closed = morph_close_3x3(&sat_mask, w, h);
    let val_closed = morph_close_3x3(&val_mask, w, h);

    for mask in [&sat_mask, &val_mask, &sat_closed, &val_closed] {
        collect_filtered_boxes(
            extract_cc_boxes(mask, w, h, false),
            scale_back,
            CandidateSource::Blob,
            orig_w,
            orig_h,
            min_h,
            max_h,
            &mut candidates,
        );
    }

    for thresh in [75, 110, 150, 210] {
        let edges = build_sobel_mask(&gray, w, h, thresh);
        let dilated = dilate_3x3(&edges, w, h);
        for (m, conn) in [(&edges, true), (&dilated, true)] {
            collect_filtered_boxes(
                extract_cc_boxes(m, w, h, conn),
                scale_back,
                CandidateSource::Contour,
                orig_w,
                orig_h,
                min_h,
                max_h,
                &mut candidates,
            );
        }
    }

    let (work_small, scale_back_small) = prepare_working_image(image, 320_000.0);
    let sw = work_small.width as usize;
    let sh = work_small.height as usize;
    let mut sgray = vec![0u8; sw * sh];
    rgb_to_gray_bt601(&work_small.data, &mut sgray);
    for thresh in [80, 140] {
        let edges = build_sobel_mask(&sgray, sw, sh, thresh);
        let dilated = dilate_3x3(&edges, sw, sh);
        collect_filtered_boxes(
            extract_cc_boxes(&dilated, sw, sh, true),
            scale_back_small,
            CandidateSource::Contour,
            orig_w,
            orig_h,
            min_h,
            max_h,
            &mut candidates,
        );
    }

    non_max_suppression(&candidates, 0.45)
}
