use std::collections::HashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use web_time::Instant;

use crate::detect::{
    CandidateSource, CardCandidate, detect_card_candidates_fallback_extra,
    detect_card_candidates_fast, iou, non_max_suppression,
};
use crate::error::DeckVisionError;
#[cfg(feature = "decode")]
use crate::image_io::decode_image_bytes;
use crate::image_io::{RgbImage, rgba_to_rgb};
use crate::index::{CardKind, TemplateIndex};
use crate::matcher::{MatchResult, MatchScratch, match_candidate};
use crate::share_code::generate_share_code;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeckOutput {
    pub characters: Vec<i64>,
    pub cards: Vec<i64>,
    pub code: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RecognitionTiming {
    pub decode_ms: f64,
    pub detect_ms: f64,
    pub match_ms: f64,
    pub grid_ms: f64,
    pub select_ms: f64,
    pub share_code_ms: f64,
    pub total_ms: f64,
    pub used_fallback: bool,
    pub candidates_detected: usize,
}

#[cfg(feature = "decode")]
pub fn recognize_image_bytes(
    bytes: &[u8],
    index: &TemplateIndex,
) -> Result<(DeckOutput, RecognitionTiming), DeckVisionError> {
    let t_total = Instant::now();
    let t_decode = Instant::now();
    let image = decode_image_bytes(bytes)?;
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

    let (output, mut timing) = recognize_rgb_image(&image, index)?;
    timing.decode_ms = decode_ms;
    timing.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    Ok((output, timing))
}

pub fn recognize_rgba_image(
    width: u32,
    height: u32,
    rgba: &[u8],
    index: &TemplateIndex,
) -> Result<(DeckOutput, RecognitionTiming), DeckVisionError> {
    let t_total = Instant::now();
    let t_decode = Instant::now();
    let image = rgba_to_rgb(width, height, rgba)?;
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

    let (output, mut timing) = recognize_rgb_image(&image, index)?;
    timing.decode_ms = decode_ms;
    timing.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    Ok((output, timing))
}

pub fn recognize_rgb_image(
    image: &RgbImage,
    index: &TemplateIndex,
) -> Result<(DeckOutput, RecognitionTiming), DeckVisionError> {
    let t_total = Instant::now();
    let mut timing = RecognitionTiming::default();

    // Pass 1: Fast Path.
    let t_det = Instant::now();
    let fast_candidates = detect_card_candidates_fast(image);
    timing.detect_ms = t_det.elapsed().as_secs_f64() * 1000.0;
    timing.candidates_detected = fast_candidates.len();

    let mut raw_matches = if !fast_candidates.is_empty() {
        let t_m = Instant::now();
        let m = match_candidates_parallel(image, &fast_candidates, index);
        timing.match_ms = t_m.elapsed().as_secs_f64() * 1000.0;
        m
    } else {
        Vec::new()
    };

    let t_g = Instant::now();
    raw_matches = expand_grid_matches(image, raw_matches, index);
    timing.grid_ms = t_g.elapsed().as_secs_f64() * 1000.0;

    let fast_result = try_finalize_deck(&raw_matches, index, &mut timing);
    match fast_result {
        Ok(output) => {
            timing.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            Ok((output, timing))
        }
        Err(_) => {
            // Pass 2: Fallback Path (adds multi-threshold Sobel + closed blobs + second scale).
            timing.used_fallback = true;
            let t_det2 = Instant::now();
            let fallback_candidates = detect_card_candidates_fallback_extra(image);
            timing.detect_ms += t_det2.elapsed().as_secs_f64() * 1000.0;

            // Only match newly discovered boxes that don't duplicate already matched candidates.
            let new_candidates: Vec<CardCandidate> = fallback_candidates
                .into_iter()
                .filter(|c| !fast_candidates.iter().any(|fc| iou(*c, *fc) > 0.85))
                .collect();
            timing.candidates_detected = fast_candidates.len() + new_candidates.len();

            if timing.candidates_detected == 0 {
                return Err(DeckVisionError::with_details(
                    "not_enough_cards",
                    "No card-like rectangles were detected.",
                    json!({ "detected": 0 }),
                ));
            }

            let t_m2 = Instant::now();
            let extra_matches = match_candidates_parallel(image, &new_candidates, index);
            timing.match_ms += t_m2.elapsed().as_secs_f64() * 1000.0;

            let mut combined = raw_matches;
            combined.extend(extra_matches);

            let t_g2 = Instant::now();
            combined = expand_grid_matches(image, combined, index);
            timing.grid_ms += t_g2.elapsed().as_secs_f64() * 1000.0;

            let output = try_finalize_deck(&combined, index, &mut timing)?;
            timing.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            Ok((output, timing))
        }
    }
}

fn repair_deck_legality(ordered: &mut [MatchResult], index: &TemplateIndex) {
    for (kind, limit) in [(CardKind::Character, 1usize), (CardKind::Action, 2usize)] {
        loop {
            let mut counts: HashMap<i64, usize> = HashMap::with_capacity(ordered.len());
            for m in ordered.iter().filter(|m| m.kind == kind) {
                let id = index.cards[m.card_idx].id;
                *counts.entry(id).or_insert(0) += 1;
            }
            let mut best_swap: Option<(usize, usize, f32)> = None;
            for (slot_idx, m) in ordered.iter().enumerate() {
                if m.kind != kind {
                    continue;
                }
                let cur_id = index.cards[m.card_idx].id;
                if counts.get(&cur_id).copied().unwrap_or(0) <= limit {
                    continue;
                }
                if m.second_card_idx == m.card_idx || m.second_score < 0.58 {
                    continue;
                }
                let Some(alt_card) = index.cards.get(m.second_card_idx) else {
                    continue;
                };
                if alt_card.kind != kind {
                    continue;
                }
                if counts.get(&alt_card.id).copied().unwrap_or(0) >= limit {
                    continue;
                }
                if best_swap.is_none_or(|(_, _, margin)| m.margin < margin) {
                    best_swap = Some((slot_idx, m.second_card_idx, m.margin));
                }
            }
            let Some((slot_idx, alt_idx, _)) = best_swap else {
                break;
            };
            ordered[slot_idx].card_idx = alt_idx;
            ordered[slot_idx].score = ordered[slot_idx].second_score;
        }
    }
}

fn try_finalize_deck(
    raw_matches: &[MatchResult],
    index: &TemplateIndex,
    timing: &mut RecognitionTiming,
) -> Result<DeckOutput, DeckVisionError> {
    if raw_matches.len() < 33 {
        return Err(DeckVisionError::with_details(
            "not_enough_cards",
            "Fewer than 33 detected rectangles matched known cards confidently.",
            json!({ "detected": timing.candidates_detected, "matched": raw_matches.len() }),
        ));
    }

    let t_sel = Instant::now();
    let mut ordered = choose_deck_matches(raw_matches)?;
    repair_deck_legality(&mut ordered, index);
    timing.select_ms += t_sel.elapsed().as_secs_f64() * 1000.0;

    let char_count = ordered.iter().filter(|m| m.kind == CardKind::Character).count();
    let action_count = ordered.iter().filter(|m| m.kind == CardKind::Action).count();
    if char_count != 3 || action_count != 30 {
        return Err(DeckVisionError::with_details(
            "wrong_card_counts",
            "The image did not resolve to exactly 3 character cards and 30 action cards.",
            json!({
                "characters": char_count,
                "actions": action_count,
                "matches": ordered.len(),
            }),
        ));
    }

    let mut share_ids = Vec::with_capacity(33);
    for m in ordered.iter() {
        share_ids.push(index.cards[m.card_idx].share_id);
    }

    let t_sc = Instant::now();
    let code = generate_share_code(&share_ids, None)?;
    timing.share_code_ms += t_sc.elapsed().as_secs_f64() * 1000.0;

    Ok(DeckOutput {
        characters: ordered[..3]
            .iter()
            .map(|m| index.cards[m.card_idx].id)
            .collect(),
        cards: ordered[3..]
            .iter()
            .map(|m| index.cards[m.card_idx].id)
            .collect(),
        code,
    })
}

fn match_candidates_parallel(
    image: &RgbImage,
    candidates: &[CardCandidate],
    index: &TemplateIndex,
) -> Vec<MatchResult> {
    #[cfg(feature = "parallel")]
    {
        candidates
            .par_iter()
            .map_init(MatchScratch::new, |scratch, &cand| {
                match_candidate(image, cand, index, scratch)
            })
            .flatten()
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = MatchScratch::new();
        candidates
            .iter()
            .filter_map(|&cand| match_candidate(image, cand, index, &mut scratch))
            .collect()
    }
}

pub fn expand_grid_matches(
    image: &RgbImage,
    raw_matches: Vec<MatchResult>,
    index: &TemplateIndex,
) -> Vec<MatchResult> {
    let mut inferred: Vec<CardCandidate> = Vec::new();
    for (kind, expected_count) in [(CardKind::Character, 3usize), (CardKind::Action, 30usize)] {
        let filtered: Vec<MatchResult> = raw_matches
            .iter()
            .filter(|m| m.kind == kind && m.score >= 0.72 && m.margin >= 0.012)
            .copied()
            .collect();
        inferred.extend(infer_grid_cells_from_matches(&filtered, expected_count));
    }

    let missing_cells: Vec<CardCandidate> = non_max_suppression(&inferred, 0.45)
        .into_iter()
        .filter(|cand| !raw_matches.iter().any(|m| iou(*cand, m.candidate) > 0.35))
        .collect();

    if missing_cells.is_empty() {
        return raw_matches;
    }

    #[cfg(feature = "parallel")]
    let additions: Vec<MatchResult> = missing_cells
        .par_iter()
        .map_init(MatchScratch::new, |scratch, &cand| {
            match_candidate_with_jitter(image, cand, index, scratch)
        })
        .flatten()
        .collect();
    #[cfg(not(feature = "parallel"))]
    let additions: Vec<MatchResult> = {
        let mut scratch = MatchScratch::new();
        missing_cells
            .iter()
            .filter_map(|&cand| match_candidate_with_jitter(image, cand, index, &mut scratch))
            .collect()
    };

    let mut out = raw_matches;
    out.extend(additions);
    out
}

fn match_candidate_with_jitter(
    image: &RgbImage,
    candidate: CardCandidate,
    index: &TemplateIndex,
    scratch: &mut MatchScratch,
) -> Option<MatchResult> {
    let mut best = match_candidate(image, candidate, index, scratch);
    if let Some(ref b) = best
        && b.score >= 0.84
        && b.margin >= 0.04
    {
        return best;
    }

    let img_w = image.width as i32;
    let img_h = image.height as i32;
    let radius = 1.max(((candidate.w.min(candidate.h) as f64) * 0.02).round() as i32);
    for dx in [-radius, 0, radius] {
        for dy in [-radius, 0, radius] {
            if dx == 0 && dy == 0 {
                continue;
            }
            let max_x = (img_w - candidate.w).max(0);
            let max_y = (img_h - candidate.h).max(0);
            let shifted = CardCandidate {
                x: (candidate.x + dx).clamp(0, max_x),
                y: (candidate.y + dy).clamp(0, max_y),
                w: candidate.w,
                h: candidate.h,
                source: candidate.source,
            };
            if let Some(m) = match_candidate(image, shifted, index, scratch)
                && best.as_ref().is_none_or(|b| m.score > b.score)
            {
                best = Some(m);
            }
        }
    }
    best
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        (vals[mid - 1] + vals[mid]) * 0.5
    } else {
        vals[mid]
    }
}

pub fn infer_grid_cells_from_matches(
    matches: &[MatchResult],
    expected_count: usize,
) -> Vec<CardCandidate> {
    if matches.len() < 2 {
        return Vec::new();
    }

    let mut inferred = Vec::new();
    for group in cluster_match_size(matches) {
        if group.len() < 2 {
            continue;
        }
        let mut hs: Vec<f64> = group.iter().map(|m| m.candidate.h as f64).collect();
        let mut ws: Vec<f64> = group.iter().map(|m| m.candidate.w as f64).collect();
        let median_h = median_f64(&mut hs);
        let median_w = median_f64(&mut ws);

        let rows = cluster_match_rows(&group, (median_h * 0.45).max(8.0));
        let useful_rows: Vec<Vec<MatchResult>> =
            rows.into_iter().filter(|r| r.len() >= 2).collect();
        if useful_rows.is_empty() {
            continue;
        }

        let xs_raw: Vec<i32> = useful_rows
            .iter()
            .flat_map(|r| r.iter().map(|m| m.candidate.x))
            .collect();
        let global_xs = cluster_axis_values(&xs_raw, (median_w * 0.45).max(6.0));
        if global_xs.len() < 2 {
            continue;
        }

        let (target_cols, target_rows) = if expected_count == 3 {
            let max_row_len = useful_rows.iter().map(|r| r.len()).max().unwrap_or(0);
            (3usize.min(max_row_len), 1usize)
        } else {
            let row_lengths: Vec<usize> = useful_rows.iter().map(|r| r.len()).collect();
            let mut best_len = 0usize;
            let mut best_freq = 0usize;
            for &len in &row_lengths {
                let freq = row_lengths.iter().filter(|&&l| l == len).count();
                if (freq, len) > (best_freq, best_len) {
                    best_freq = freq;
                    best_len = len;
                }
            }
            let t_rows = expected_count.div_ceil(best_len.max(1));
            let min_cols_needed = expected_count.div_ceil(useful_rows.len().max(1));
            let t_cols = global_xs.len().min(best_len.max(min_cols_needed));
            (t_cols, t_rows)
        };

        if target_cols < 2 {
            continue;
        }

        let selected_xs = choose_axis_window(&global_xs, target_cols);
        let chosen_rows = choose_row_window(&useful_rows, target_rows.min(useful_rows.len()));
        let row_y_values: Vec<f64> = chosen_rows
            .iter()
            .map(|row| {
                let mut ys: Vec<f64> = row.iter().map(|m| m.candidate.y as f64).collect();
                median_f64(&mut ys)
            })
            .collect();
        let selected_ys = choose_axis_positions(&row_y_values, target_rows);

        for &row_y in &selected_ys {
            for &x in &selected_xs {
                inferred.push(CardCandidate {
                    x: x.round() as i32,
                    y: (row_y.round() as i32).max(0),
                    w: median_w.round() as i32,
                    h: median_h.round() as i32,
                    source: CandidateSource::Grid,
                });
            }
        }
    }
    inferred
}

fn cluster_match_size(matches: &[MatchResult]) -> Vec<Vec<MatchResult>> {
    let mut sorted = matches.to_vec();
    sorted.sort_by_key(|m| m.candidate.h);
    let mut groups: Vec<Vec<MatchResult>> = Vec::new();
    for m in sorted {
        let mut placed = false;
        for group in &mut groups {
            let mut hs: Vec<f64> = group.iter().map(|item| item.candidate.h as f64).collect();
            let med_h = median_f64(&mut hs);
            if ((m.candidate.h as f64) - med_h).abs() <= (med_h * 0.25).max(10.0) {
                group.push(m);
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![m]);
        }
    }
    groups
}

fn cluster_match_rows(matches: &[MatchResult], threshold: f64) -> Vec<Vec<MatchResult>> {
    let mut sorted = matches.to_vec();
    sorted.sort_by_key(|m| m.candidate.y);
    let mut rows: Vec<Vec<MatchResult>> = Vec::new();
    for m in sorted {
        let mut placed = false;
        for row in &mut rows {
            let mut ys: Vec<f64> = row.iter().map(|item| item.candidate.y as f64).collect();
            let row_y = median_f64(&mut ys);
            if ((m.candidate.y as f64) - row_y).abs() <= threshold {
                row.push(m);
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push(vec![m]);
        }
    }
    rows
}

fn cluster_axis_values(values: &[i32], threshold: f64) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mut clusters: Vec<Vec<f64>> = Vec::new();
    for v in sorted {
        let vf = v as f64;
        let mut placed = false;
        for cluster in &mut clusters {
            let mut copy = cluster.clone();
            let med = median_f64(&mut copy);
            if (vf - med).abs() <= threshold {
                cluster.push(vf);
                placed = true;
                break;
            }
        }
        if !placed {
            clusters.push(vec![vf]);
        }
    }
    clusters
        .into_iter()
        .map(|mut c| median_f64(&mut c))
        .collect()
}

fn std_dev(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / (vals.len() as f64);
    var.sqrt()
}

fn choose_axis_window(values: &[f64], count: usize) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() <= count {
        return sorted;
    }
    let mut best = sorted[..count].to_vec();
    let mut best_cost = f64::INFINITY;
    for start in 0..=sorted.len() - count {
        let window = &sorted[start..start + count];
        let diffs: Vec<f64> = window.windows(2).map(|w| w[1] - w[0]).collect();
        let cost = if diffs.is_empty() {
            0.0
        } else {
            let min_d = diffs.iter().copied().fold(f64::INFINITY, f64::min);
            let max_d = diffs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            std_dev(&diffs) + (max_d - min_d) * 0.25
        };
        if cost < best_cost {
            best_cost = cost;
            best = window.to_vec();
        }
    }
    best
}

fn choose_axis_positions(values: &[f64], count: usize) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.is_empty() || count == 0 {
        return Vec::new();
    }
    if sorted.len() >= count {
        return choose_axis_window(&sorted, count);
    }
    if sorted.len() == 1 {
        return sorted;
    }
    let mut diffs: Vec<f64> = sorted
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 1.0)
        .collect();
    if diffs.is_empty() {
        return sorted;
    }
    let min_diff = diffs.iter().copied().fold(f64::INFINITY, f64::min);
    let mut unit_diffs: Vec<f64> = diffs
        .iter()
        .copied()
        .filter(|&d| d <= min_diff * 1.45)
        .collect();
    let step = if unit_diffs.is_empty() {
        median_f64(&mut diffs)
    } else {
        median_f64(&mut unit_diffs)
    };

    // First fill any internal gaps (e.g. a skipped middle row where gap ≈ 2 * step)
    // without ever dropping any already-observed row in `sorted`.
    let mut positions = Vec::with_capacity(count);
    let mut inserted = 0usize;
    positions.push(sorted[0]);
    for w in sorted.windows(2) {
        let gap = w[1] - w[0];
        let remaining_budget = count.saturating_sub(sorted.len() + inserted);
        if gap > step * 1.55 && remaining_budget > 0 {
            let missing = ((gap / step).round() as usize).saturating_sub(1);
            let slots = missing.min(remaining_budget);
            let sub_step = gap / ((missing + 1) as f64);
            for m in 1..=slots {
                positions.push(w[0] + sub_step * (m as f64));
                inserted += 1;
            }
        }
        positions.push(w[1]);
    }

    while positions.len() < count {
        let before = positions[0] - step;
        let after = positions[positions.len() - 1] + step;
        positions.push(after);
        if positions.len() >= count {
            break;
        }
        if before >= 0.0 {
            positions.insert(0, before);
        }
    }
    positions.truncate(count);
    positions.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    positions
}

fn choose_row_window(rows: &[Vec<MatchResult>], count: usize) -> Vec<Vec<MatchResult>> {
    let mut sorted = rows.to_vec();
    sorted.sort_by(|a, b| {
        let mut ya: Vec<f64> = a.iter().map(|m| m.candidate.y as f64).collect();
        let mut yb: Vec<f64> = b.iter().map(|m| m.candidate.y as f64).collect();
        median_f64(&mut ya)
            .partial_cmp(&median_f64(&mut yb))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if sorted.len() <= count {
        return sorted;
    }
    let mut best = sorted[..count].to_vec();
    let mut best_score = f64::NEG_INFINITY;
    for start in 0..=sorted.len() - count {
        let window = &sorted[start..start + count];
        let score: f64 = window.iter().map(|r| r.len() as f64).sum::<f64>()
            + window
                .iter()
                .flat_map(|r| r.iter())
                .map(|m| m.score as f64)
                .sum::<f64>();
        if score > best_score {
            best_score = score;
            best = window.to_vec();
        }
    }
    best
}

pub fn choose_deck_matches(raw_matches: &[MatchResult]) -> Result<Vec<MatchResult>, DeckVisionError> {
    let deduped = dedupe_matches(raw_matches);
    let mut characters: Vec<MatchResult> = deduped
        .iter()
        .filter(|m| m.kind == CardKind::Character)
        .copied()
        .collect();
    let mut actions: Vec<MatchResult> = deduped
        .iter()
        .filter(|m| m.kind == CardKind::Action)
        .copied()
        .collect();

    characters = select_dominant_size_group(&characters, 3);
    actions = select_dominant_size_group(&actions, 30);
    characters = select_spatial_group(&characters, 3);
    actions = select_spatial_group(&actions, 30);

    if characters.len() < 3 || actions.len() < 30 {
        return Err(DeckVisionError::with_details(
            "not_enough_cards",
            "Could not find a complete 3-character and 30-action deck after filtering matches.",
            json!({
                "characters": characters.len(),
                "actions": actions.len(),
                "raw_matches": raw_matches.len(),
            }),
        ));
    }

    let mut out = order_matches(&characters[..3]);
    out.extend(order_matches(&actions[..30]));
    Ok(out)
}

fn dedupe_matches(matches: &[MatchResult]) -> Vec<MatchResult> {
    let mut ordered = matches.to_vec();
    ordered.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<MatchResult> = Vec::with_capacity(ordered.len());
    for m in ordered {
        if kept.iter().any(|o| iou(m.candidate, o.candidate) > 0.35) {
            continue;
        }
        kept.push(m);
    }
    kept
}

fn select_dominant_size_group(matches: &[MatchResult], count: usize) -> Vec<MatchResult> {
    if matches.len() <= count {
        return matches.to_vec();
    }
    let groups: Vec<Vec<MatchResult>> = cluster_match_size(matches)
        .into_iter()
        .filter(|g| g.len() >= count)
        .collect();
    if groups.is_empty() {
        return matches.to_vec();
    }
    groups
        .into_iter()
        .max_by(|a, b| {
            let sa: f64 = a.iter().map(|m| m.score as f64).sum();
            let sb: f64 = b.iter().map(|m| m.score as f64).sum();
            a.len()
                .cmp(&b.len())
                .then_with(|| sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal))
        })
        .unwrap_or_else(|| matches.to_vec())
}

pub fn select_spatial_group(matches: &[MatchResult], count: usize) -> Vec<MatchResult> {
    if matches.len() <= count {
        return matches.to_vec();
    }

    let mut ws: Vec<f64> = matches.iter().map(|m| m.candidate.w as f64).collect();
    let median_w = median_f64(&mut ws);
    let x_threshold = (median_w * 0.45).max(8.0);
    let x_supported: Vec<MatchResult> = matches
        .iter()
        .filter(|m| {
            matches
                .iter()
                .filter(|other| ((m.candidate.x - other.candidate.x) as f64).abs() <= x_threshold)
                .count()
                >= 3
        })
        .cloned()
        .collect();

    let pool = if x_supported.len() >= count {
        x_supported
    } else {
        matches.to_vec()
    };
    if pool.len() <= count {
        return pool;
    }

    let mut ordered = pool.clone();
    ordered.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let seed_count = ordered.len().min(count + 12);
    let mut best = ordered[..count].to_vec();
    let mut best_cost = f64::INFINITY;

    for seed in &ordered[..seed_count] {
        let mut group = pool.clone();
        group.sort_by(|a, b| {
            let ca = (a.candidate.cy() - seed.candidate.cy()).abs() * 0.15
                + (a.candidate.cx() - seed.candidate.cx()).abs() * 0.03
                - (a.score as f64);
            let cb = (b.candidate.cy() - seed.candidate.cy()).abs() * 0.15
                + (b.candidate.cx() - seed.candidate.cx()).abs() * 0.03
                - (b.score as f64);
            ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
        });
        group.truncate(count);
        if group.len() != count {
            continue;
        }
        let xs: Vec<f64> = group.iter().map(|m| m.candidate.cx()).collect();
        let ys: Vec<f64> = group.iter().map(|m| m.candidate.cy()).collect();
        let score_penalty: f64 = group.iter().map(|m| 1.0 - (m.score as f64)).sum();
        let cost = std_dev(&xs) * 0.05 + std_dev(&ys) * 0.08 + score_penalty;
        if cost < best_cost {
            best_cost = cost;
            best = group;
        }
    }

    best.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    best
}

pub fn order_matches(matches: &[MatchResult]) -> Vec<MatchResult> {
    if matches.is_empty() {
        return Vec::new();
    }
    let mut sorted_by_y = matches.to_vec();
    sorted_by_y.sort_by(|a, b| {
        a.candidate
            .cy()
            .partial_cmp(&b.candidate.cy())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut hs: Vec<f64> = matches.iter().map(|m| m.candidate.h as f64).collect();
    let median_h = median_f64(&mut hs);
    let row_threshold = (median_h * 0.55).max(12.0);

    let mut rows: Vec<Vec<MatchResult>> = Vec::new();
    for m in sorted_by_y {
        let mut placed = false;
        for row in &mut rows {
            let row_y = row.iter().map(|x| x.candidate.cy()).sum::<f64>() / (row.len() as f64);
            if (m.candidate.cy() - row_y).abs() <= row_threshold {
                row.push(m);
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push(vec![m]);
        }
    }

    rows.sort_by(|a, b| {
        let ya = a.iter().map(|x| x.candidate.cy()).sum::<f64>() / (a.len() as f64);
        let yb = b.iter().map(|x| x.candidate.cy()).sum::<f64>() / (b.len() as f64);
        ya.partial_cmp(&yb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut ordered = Vec::with_capacity(matches.len());
    for mut row in rows {
        row.sort_by(|a, b| {
            a.candidate
                .cx()
                .partial_cmp(&b.candidate.cx())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ordered.extend(row);
    }
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::CardAsset;

    fn make_synthetic_card(color: [u8; 3], seed_pattern: u8) -> RgbImage {
        let w = 70u32;
        let h = 120u32;
        let mut data = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 3) as usize;
                if x < 2 || x >= w - 2 || y < 2 || y >= h - 2 {
                    data[off] = 20;
                    data[off + 1] = 20;
                    data[off + 2] = 20;
                } else if (x as i32 - 35).abs() <= 14 && ((y as i32 - 60).abs() <= 20) {
                    // Distinct inner glyph pattern per card so coarse ZNCC and fine L1 separate them cleanly.
                    let stripe = ((x + y + seed_pattern as u32 * 5) % 17) as u8;
                    if stripe < 6 {
                        data[off] = 250;
                        data[off + 1] = 250;
                        data[off + 2] = 250;
                    } else {
                        data[off] = color[0].saturating_add(40);
                        data[off + 1] = color[1].saturating_sub(30);
                        data[off + 2] = color[2].saturating_add(20);
                    }
                } else {
                    data[off] = color[0];
                    data[off + 1] = color[1];
                    data[off + 2] = color[2];
                }
            }
        }
        RgbImage::new(w, h, data)
    }

    #[test]
    fn synthetic_grid_detects_all_33_cards() {
        let mut specs = Vec::new();
        for i in 0..33u32 {
            let kind = if i < 3 {
                CardKind::Character
            } else {
                CardKind::Action
            };
            let color = [
                ((30 + i * 17) % 220) as u8,
                ((80 + i * 29) % 220) as u8,
                ((150 + i * 43) % 220) as u8,
            ];
            let card = CardAsset {
                id: 100 + i as i64,
                share_id: (1 + i) as u16,
                kind,
                name: format!("C{i}"),
                english_name: format!("Card {i}"),
                card_face: format!("C{i}"),
                image_path: format!("C{i}.png"),
            };
            specs.push((card, make_synthetic_card(color, i as u8)));
        }
        let index = TemplateIndex::build_from_images(&specs);

        let cw = 620u32;
        let ch = 900u32;
        let mut canvas = RgbImage::new(cw, ch, vec![245u8; (cw * ch * 3) as usize]);

        let mut positions = Vec::new();
        for i in 0..3u32 {
            positions.push((120 + i * 120, 30, i as usize));
        }
        for i in 0..30u32 {
            let row = i / 6;
            let col = i % 6;
            positions.push((30 + col * 92, 190 + row * 130, (3 + i) as usize));
        }

        for (px, py, idx) in positions {
            let card_img = &specs[idx].1;
            for y in 0..card_img.height {
                let src_row = (y * card_img.width * 3) as usize;
                let dst_row = (((py + y) * cw + px) * 3) as usize;
                let row_bytes = (card_img.width * 3) as usize;
                canvas.data[dst_row..dst_row + row_bytes]
                    .copy_from_slice(&card_img.data[src_row..src_row + row_bytes]);
            }
        }

        let (output, _timing) = recognize_rgb_image(&canvas, &index).unwrap();
        assert_eq!(output.characters, vec![100, 101, 102]);
        assert_eq!(output.cards.len(), 30);
    }

    #[test]
    fn not_enough_cards_error() {
        let card = CardAsset {
            id: 1,
            share_id: 1,
            kind: CardKind::Character,
            name: "A".into(),
            english_name: "A".into(),
            card_face: "A".into(),
            image_path: "A.png".into(),
        };
        let index = TemplateIndex::build_from_images(&[(card, make_synthetic_card([20, 50, 90], 1))]);
        let canvas = RgbImage::new(300, 300, vec![255u8; 300 * 300 * 3]);
        let err = recognize_rgb_image(&canvas, &index).unwrap_err();
        assert_eq!(err.code(), "not_enough_cards");
    }

    #[test]
    fn grid_inference_ignores_outlier_column() {
        let mut matches = Vec::new();
        for row in 0..5 {
            for col in 0..6 {
                matches.push(MatchResult {
                    candidate: CardCandidate {
                        x: 30 + col * 92,
                        y: 190 + row * 130,
                        w: 70,
                        h: 120,
                        source: CandidateSource::Contour,
                    },
                    card_idx: 0,
                    second_card_idx: 0,
                    score: 0.9,
                    margin: 0.1,
                    second_score: 0.8,
                    kind: CardKind::Action,
                });
            }
        }
        matches.push(MatchResult {
            candidate: CardCandidate {
                x: 700,
                y: 190 + 2 * 130,
                w: 70,
                h: 120,
                source: CandidateSource::Contour,
            },
            card_idx: 0,
            second_card_idx: 0,
            score: 0.85,
            margin: 0.05,
            second_score: 0.8,
            kind: CardKind::Action,
        });
        let inferred = infer_grid_cells_from_matches(&matches, 30);
        assert_eq!(inferred.len(), 30);
        assert!(inferred.iter().all(|c| c.x < 700));
    }

    #[test]
    fn spatial_selection_removes_unsupported_edge_column() {
        let mut matches = Vec::new();
        for row in 0..5 {
            for col in 0..6 {
                matches.push(MatchResult {
                    candidate: CardCandidate {
                        x: 30 + col * 92,
                        y: 190 + row * 130,
                        w: 70,
                        h: 120,
                        source: CandidateSource::Contour,
                    },
                    card_idx: 0,
                    second_card_idx: 0,
                    score: 0.9,
                    margin: 0.1,
                    second_score: 0.8,
                    kind: CardKind::Action,
                });
            }
        }
        for y in [450, 800] {
            matches.push(MatchResult {
                candidate: CardCandidate {
                    x: 700,
                    y,
                    w: 70,
                    h: 120,
                    source: CandidateSource::Contour,
                },
                card_idx: 0,
                second_card_idx: 0,
                score: 0.85,
                margin: 0.05,
                second_score: 0.8,
                kind: CardKind::Action,
            });
        }
        let selected = select_spatial_group(&matches, 30);
        assert_eq!(selected.len(), 30);
        assert!(selected.iter().all(|m| m.candidate.x < 700));
    }
}
