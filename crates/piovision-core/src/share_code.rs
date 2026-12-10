use std::sync::OnceLock;

use aho_corasick::AhoCorasick;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde_json::json;

use crate::error::DeckVisionError;

const EMBEDDED_BLOCK_WORDS: &str = include_str!("../../../data/block_words.txt");

static DEFAULT_BLOCK_AUTOMATON: OnceLock<Option<AhoCorasick>> = OnceLock::new();

fn build_automaton<'a>(words: impl Iterator<Item = &'a str>) -> Option<AhoCorasick> {
    let patterns: Vec<&str> = words
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .collect();
    if patterns.is_empty() {
        return None;
    }
    AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .build(patterns)
        .ok()
}

fn default_block_automaton() -> Option<&'static AhoCorasick> {
    DEFAULT_BLOCK_AUTOMATON
        .get_or_init(|| build_automaton(EMBEDDED_BLOCK_WORDS.lines()))
        .as_ref()
}

pub fn load_default_block_words() -> Vec<String> {
    EMBEDDED_BLOCK_WORDS
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

pub fn encode_share_ids(share_ids: &[u16], seed: u8) -> Result<[u8; 51], DeckVisionError> {
    if share_ids.len() != 33 {
        return Err(DeckVisionError::with_details(
            "invalid_share_ids",
            format!("expected 33 share IDs, got {}", share_ids.len()),
            json!({ "count": share_ids.len() }),
        ));
    }

    let mut padded = [0u16; 34];
    for (i, &val) in share_ids.iter().enumerate() {
        if val > 0x0FFF {
            return Err(DeckVisionError::new(
                "invalid_share_ids",
                "share IDs must fit in 12 bits",
            ));
        }
        padded[i] = val;
    }

    let mut reordered = [0u8; 51];
    for i in 0..17 {
        let left = padded[i * 2];
        let right = padded[i * 2 + 1];
        reordered[i * 3] = (left >> 4) as u8;
        reordered[i * 3 + 1] = (((left & 0x0F) << 4) | (right >> 8)) as u8;
        reordered[i * 3 + 2] = (right & 0xFF) as u8;
    }

    let mut out = [0u8; 51];
    for i in 0..25 {
        out[i * 2] = reordered[i].wrapping_add(seed);
        out[i * 2 + 1] = reordered[i + 25].wrapping_add(seed);
    }
    out[50] = seed;
    Ok(out)
}

pub fn decode_share_code(code: &str) -> Result<(Vec<u16>, u8), DeckVisionError> {
    let payload = BASE64_STANDARD.decode(code.trim()).map_err(|e| {
        DeckVisionError::with_details(
            "invalid_share_code",
            "Share code is not valid base64.",
            json!({ "cause": e.to_string() }),
        )
    })?;
    if payload.len() != 51 {
        return Err(DeckVisionError::with_details(
            "invalid_share_code",
            format!("expected a 51-byte share-code payload, got {}", payload.len()),
            json!({ "len": payload.len() }),
        ));
    }

    let seed = payload[50];
    let mut reordered = [0u8; 51];
    for i in 0..25 {
        reordered[i] = payload[i * 2].wrapping_sub(seed);
        reordered[i + 25] = payload[i * 2 + 1].wrapping_sub(seed);
    }

    let mut share_ids = Vec::with_capacity(33);
    for i in 0..16 {
        let a = reordered[i * 3] as u16;
        let b = reordered[i * 3 + 1] as u16;
        let c = reordered[i * 3 + 2] as u16;
        share_ids.push((a << 4) + (b >> 4));
        share_ids.push(((b & 0x0F) << 8) + c);
    }
    let a = reordered[48] as u16;
    let b = reordered[49] as u16;
    share_ids.push((a << 4) + (b >> 4));
    Ok((share_ids, seed))
}

pub fn generate_share_code(
    share_ids: &[u16],
    block_words: Option<&[String]>,
) -> Result<String, DeckVisionError> {
    let custom_automaton = block_words.and_then(|words| build_automaton(words.iter().map(String::as_str)));
    let matcher: Option<&AhoCorasick> = match block_words {
        Some(_) => custom_automaton.as_ref(),
        None => default_block_automaton(),
    };

    let mut buf = [0u8; 68];
    for seed in 0u8..=255 {
        let payload = encode_share_ids(share_ids, seed)?;
        let written = BASE64_STANDARD
            .encode_slice(payload, &mut buf)
            .expect("68-byte buffer fits 51-byte base64");
        debug_assert_eq!(written, 68);
        let code_str = std::str::from_utf8(&buf[..written]).expect("base64 is ascii");
        let blocked = matcher.is_some_and(|ac| ac.is_match(code_str));
        if !blocked {
            return Ok(code_str.to_owned());
        }
    }

    Err(DeckVisionError::with_details(
        "no_valid_share_code",
        "No seed produced a share code that avoided the block-word list.",
        json!({ "share_id_count": share_ids.len(), "seed_count": 256 }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_round_trip() {
        let share_ids: Vec<u16> = (1..=33).collect();
        let payload = encode_share_ids(&share_ids, 37).unwrap();
        let encoded = BASE64_STANDARD.encode(payload);
        let (decoded, seed) = decode_share_code(&encoded).unwrap();
        assert_eq!(seed, 37);
        assert_eq!(decoded, share_ids);
    }

    #[test]
    fn generate_share_code_skips_blocked_seed() {
        let share_ids: Vec<u16> = (1..=33).collect();
        let first = generate_share_code(&share_ids, Some(&[])).unwrap();
        let blocked = vec![first[..5].to_ascii_lowercase()];
        let second = generate_share_code(&share_ids, Some(&blocked)).unwrap();
        assert_ne!(first, second);
        assert!(!second.to_ascii_lowercase().contains(&blocked[0]));
    }
}
