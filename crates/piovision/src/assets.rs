use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use directories::ProjectDirs;
use futures::stream::{self, StreamExt};
use piovision_core::error::DeckVisionError;
use piovision_core::index::{
    CardAsset, CardKind, FINE_RGB_LEN, TemplateIndex, extract_feature_from_bytes,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha1::{Digest, Sha1};
use tempfile::NamedTempFile;

pub const DEFAULT_ENDPOINT: &str = "https://static-data.piovium.org/api/v5";
pub const MAX_DIFF_ITEMS: usize = 50;

pub fn compute_short_hash(bytes: &[u8]) -> String {
    let digest = Sha1::digest(bytes);
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn round_ms(elapsed: Duration) -> f64 {
    (elapsed.as_secs_f64() * 1000.0 * 100.0).round() / 100.0
}

#[derive(Debug, Clone, Serialize)]
pub struct AssetInfo {
    pub endpoint: String,
    pub cache_dir: String,
    pub metadata_cached: bool,
    pub templates_cached: bool,
    pub images_cached: usize,
    pub characters: usize,
    pub actions: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RefreshCardSummary {
    pub id: i64,
    pub share_id: u16,
    pub kind: CardKind,
    pub name: String,
    pub english_name: String,
    pub card_face: String,
}

impl From<&CardAsset> for RefreshCardSummary {
    fn from(card: &CardAsset) -> Self {
        Self {
            id: card.id,
            share_id: card.share_id,
            kind: card.kind,
            name: card.name.clone(),
            english_name: card.english_name.clone(),
            card_face: card.card_face.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RefreshCardUpdate {
    pub id: i64,
    pub share_id: u16,
    pub kind: CardKind,
    pub name: String,
    pub english_name: String,
    pub card_face: String,
    pub face_changed: bool,
    pub metadata_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_english_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_card_face: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RefreshTiming {
    pub metadata_ms: f64,
    pub download_ms: f64,
    pub build_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RefreshReport {
    pub forced: bool,
    pub changed: bool,
    pub initial_build: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_templates_version: Option<String>,
    pub templates_bytes: usize,
    pub previous_cards: usize,
    pub previous_characters: usize,
    pub previous_actions: usize,
    pub downloaded: usize,
    pub reused: usize,
    pub added_count: usize,
    pub removed_count: usize,
    pub updated_count: usize,
    pub face_updated_count: usize,
    pub metadata_updated_count: usize,
    pub diff_truncated: bool,
    pub added: Vec<RefreshCardSummary>,
    pub removed: Vec<RefreshCardSummary>,
    pub updated: Vec<RefreshCardUpdate>,
    pub timing: RefreshTiming,
}

pub struct RefreshOutcome {
    pub cards: Vec<CardAsset>,
    pub index: TemplateIndex,
    pub bin: Vec<u8>,
    pub templates_version: String,
    pub report: RefreshReport,
}

#[derive(Debug, Deserialize)]
struct ApiResponse {
    success: bool,
    data: Vec<ApiCardItem>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ApiCardItem {
    id: Option<i64>,
    share_id: Option<u16>,
    card_face: Option<String>,
    name: Option<String>,
    english_name: Option<String>,
}

pub fn default_cache_dir() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("", "piovision", "piovision") {
        proj.cache_dir().to_path_buf()
    } else {
        std::env::temp_dir().join("piovision-cache")
    }
}

pub fn resolve_endpoint(endpoint: Option<&str>) -> String {
    let raw = endpoint
        .map(str::to_owned)
        .or_else(|| std::env::var("ASSETS_API_ENDPOINT").ok())
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned());
    raw.trim_end_matches('/').to_owned()
}

pub fn endpoint_cache_key(endpoint: &str) -> String {
    let mut hasher = Sha1::new();
    hasher.update(endpoint.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(12);
    for b in &digest[..6] {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

#[derive(Debug, Clone)]
pub struct AssetStore {
    pub endpoint: String,
    pub cache_dir: PathBuf,
    pub metadata_path: PathBuf,
    pub templates_path: PathBuf,
}

impl AssetStore {
    pub fn new(endpoint: Option<&str>, cache_dir: Option<&Path>) -> Self {
        let endpoint = resolve_endpoint(endpoint);
        let base_dir = cache_dir
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("PIOVISION_CACHE_DIR").map(PathBuf::from))
            .or_else(|| std::env::var_os("DECK_VISION_CACHE_DIR").map(PathBuf::from))
            .unwrap_or_else(default_cache_dir);
        let scoped_dir = base_dir.join(endpoint_cache_key(&endpoint));
        Self {
            metadata_path: scoped_dir.join("cards.json"),
            templates_path: scoped_dir.join("templates.bin"),
            cache_dir: scoped_dir,
            endpoint,
        }
    }

    pub fn info(&self) -> AssetInfo {
        let cards = self.load_cards_optional();
        let characters = cards
            .iter()
            .filter(|c| c.kind == CardKind::Character)
            .count();
        let actions = cards.iter().filter(|c| c.kind == CardKind::Action).count();
        let templates_cached = self.templates_path.exists();
        AssetInfo {
            endpoint: self.endpoint.clone(),
            cache_dir: self.cache_dir.to_string_lossy().into_owned(),
            metadata_cached: self.metadata_path.exists(),
            templates_cached,
            images_cached: if templates_cached { cards.len() } else { 0 },
            characters,
            actions,
        }
    }

    pub fn load_cards_optional(&self) -> Vec<CardAsset> {
        if !self.metadata_path.exists() {
            return Vec::new();
        }
        std::fs::read(&self.metadata_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    pub fn load_cards_existing(&self) -> Result<Vec<CardAsset>, DeckVisionError> {
        let bytes = std::fs::read(&self.metadata_path).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Cached asset metadata is unreadable; run `piovision assets refresh`.",
                json!({
                    "path": self.metadata_path.to_string_lossy(),
                    "cause": e.to_string(),
                }),
            )
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Cached asset metadata is unreadable; run `piovision assets refresh`.",
                json!({
                    "path": self.metadata_path.to_string_lossy(),
                    "cause": e.to_string(),
                }),
            )
        })
    }

    /// Streams card-face downloads and extracts compact template features on the fly,
    /// avoiding holding decoded full-resolution images in RAM or writing 39 MB of raw images to disk.
    /// When `force` is false and an existing valid v4 `templates.bin` is present, unchanged
    /// `(id, card_face)` templates are reused directly; when metadata and order are also unchanged,
    /// the cached `templates.bin` is kept untouched to prevent lossy JPEG re-encoding.
    pub async fn refresh(&self, force: bool) -> Result<RefreshOutcome, DeckVisionError> {
        let t_total = Instant::now();
        std::fs::create_dir_all(&self.cache_dir).map_err(|e| {
            DeckVisionError::with_details(
                "asset_fetch_failed",
                "Failed to create asset cache directory.",
                json!({ "cause": e.to_string() }),
            )
        })?;

        let (prev_hash, prev_cards_from_bin, mut existing_pair) = if self.templates_path.exists() {
            let path = self.templates_path.clone();
            tokio::task::spawn_blocking(move || {
                let Ok(bytes) = std::fs::read(&path) else {
                    return (None, None, None);
                };
                let hash = compute_short_hash(&bytes);
                let decoded = TemplateIndex::from_bytes(&bytes).ok();
                let prev_cards = decoded.as_ref().map(|idx| idx.cards.clone());
                let pair = if force {
                    None
                } else {
                    decoded.map(|idx| (idx, bytes))
                };
                (Some(hash), prev_cards, pair)
            })
            .await
            .unwrap_or((None, None, None))
        } else {
            (None, None, None)
        };

        let previous_cards = prev_cards_from_bin.unwrap_or_else(|| self.load_cards_optional());
        let previous_cards_count = previous_cards.len();
        let previous_characters = previous_cards
            .iter()
            .filter(|c| c.kind == CardKind::Character)
            .count();
        let previous_actions = previous_cards_count.saturating_sub(previous_characters);
        let initial_build = prev_hash.is_none() && previous_cards.is_empty();

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(30))
            .pool_max_idle_per_host(16)
            .build()
            .map_err(|e| {
                DeckVisionError::with_details(
                    "asset_fetch_failed",
                    "Failed to initialize HTTP client.",
                    json!({ "cause": e.to_string() }),
                )
            })?;

        let t_meta = Instant::now();
        let char_url = format!("{}/data/beta/CHS/characters", self.endpoint);
        let act_url = format!("{}/data/beta/CHS/entities", self.endpoint);
        let (char_res, act_res) = tokio::try_join!(
            get_json_with_retry(&client, &char_url),
            get_json_with_retry(&client, &act_url),
        )?;

        let mut cards = parse_cards(&char_res, CardKind::Character);
        cards.extend(parse_cards(&act_res, CardKind::Action));
        let metadata_ms = round_ms(t_meta.elapsed());

        let diff = compute_card_diff(&previous_cards, &cards);

        let existing_lookup: HashMap<(i64, &str), usize> = existing_pair
            .as_ref()
            .map(|(idx, _)| {
                idx.cards
                    .iter()
                    .enumerate()
                    .map(|(i, c)| ((c.id, c.card_face.as_str()), i))
                    .collect()
            })
            .unwrap_or_default();

        let mut reused_indices: Vec<Option<usize>> = Vec::with_capacity(cards.len());
        let mut to_fetch: Vec<(usize, CardAsset)> = Vec::new();
        for (idx, card) in cards.iter().enumerate() {
            if let Some(&old_idx) = existing_lookup.get(&(card.id, card.card_face.as_str())) {
                reused_indices.push(Some(old_idx));
            } else {
                reused_indices.push(None);
                to_fetch.push((idx, card.clone()));
            }
        }
        drop(existing_lookup);

        let downloaded = to_fetch.len();
        let reused = cards.len().saturating_sub(downloaded);

        let is_noop = !force
            && to_fetch.is_empty()
            && existing_pair
                .as_ref()
                .is_some_and(|(existing_idx, _)| cards_semantically_equal(&existing_idx.cards, &cards));
        if is_noop && let Some((existing_idx, existing_bin)) = existing_pair.take() {
            if !self.metadata_path.exists() {
                let meta_json = serde_json::to_vec_pretty(&cards).map_err(|e| {
                    DeckVisionError::with_details(
                        "asset_fetch_failed",
                        "Failed to serialize card metadata.",
                        json!({ "cause": e.to_string() }),
                    )
                })?;
                write_atomic(&self.metadata_path, &meta_json).map_err(|e| {
                    DeckVisionError::with_details(
                        "asset_fetch_failed",
                        "Failed to write cached card metadata.",
                        json!({ "cause": e.to_string() }),
                    )
                })?;
            }
            let legacy_images = self.cache_dir.join("images");
            if legacy_images.exists() {
                let _ = std::fs::remove_dir_all(&legacy_images);
            }
            let templates_version = prev_hash
                .clone()
                .unwrap_or_else(|| compute_short_hash(&existing_bin));
            let templates_bytes = existing_bin.len();
            let report = RefreshReport {
                forced: false,
                changed: false,
                initial_build: false,
                previous_templates_version: prev_hash,
                templates_bytes,
                previous_cards: previous_cards_count,
                previous_characters,
                previous_actions,
                downloaded: 0,
                reused,
                added_count: diff.added_count,
                removed_count: diff.removed_count,
                updated_count: diff.updated_count,
                face_updated_count: diff.face_updated_count,
                metadata_updated_count: diff.metadata_updated_count,
                diff_truncated: diff.diff_truncated,
                added: diff.added,
                removed: diff.removed,
                updated: diff.updated,
                timing: RefreshTiming {
                    metadata_ms,
                    download_ms: 0.0,
                    build_ms: 0.0,
                    total_ms: round_ms(t_total.elapsed()),
                },
            };
            return Ok(RefreshOutcome {
                cards,
                index: existing_idx,
                bin: existing_bin,
                templates_version,
                report,
            });
        }

        let mut fine_slots: Vec<Option<Vec<u8>>> = vec![None; cards.len()];
        if let Some((ref existing_idx, _)) = existing_pair {
            for (idx, old_opt) in reused_indices.into_iter().enumerate() {
                if let Some(old_idx) = old_opt {
                    let off = old_idx * FINE_RGB_LEN;
                    fine_slots[idx] =
                        Some(existing_idx.fine_full_rgb[off..off + FINE_RGB_LEN].to_vec());
                }
            }
        }
        drop(existing_pair);

        let t_dl = Instant::now();
        if !to_fetch.is_empty() {
            let endpoint = self.endpoint.clone();
            let mut stream = stream::iter(to_fetch.into_iter().map(|(idx, card)| {
                let client = client.clone();
                let endpoint = endpoint.clone();
                async move {
                    let raw = download_card_bytes(&client, &endpoint, &card).await?;
                    let card_for_err = card.clone();
                    let (_coarse, fine_full) = tokio::task::spawn_blocking(move || {
                        extract_feature_from_bytes(&raw).map_err(|e| {
                            DeckVisionError::with_details(
                                "asset_cache_invalid",
                                "A downloaded card-face image is unreadable.",
                                json!({
                                    "card_face": card_for_err.card_face,
                                    "cause": e.message,
                                }),
                            )
                        })
                    })
                    .await
                    .map_err(|e| {
                        DeckVisionError::with_details(
                            "asset_cache_invalid",
                            "Card feature extraction task failed.",
                            json!({ "cause": e.to_string() }),
                        )
                    })??;
                    Ok::<_, DeckVisionError>((idx, fine_full))
                }
            }))
            .buffer_unordered(12);

            while let Some(res) = stream.next().await {
                let (idx, fine_full) = res?;
                fine_slots[idx] = Some(fine_full);
            }
        }
        let download_ms = if downloaded == 0 {
            0.0
        } else {
            round_ms(t_dl.elapsed())
        };

        let t_build = Instant::now();
        let mut fine_full_rgb = Vec::with_capacity(cards.len() * FINE_RGB_LEN);
        for slot in fine_slots {
            let bytes = slot.ok_or_else(|| {
                DeckVisionError::new("asset_cache_invalid", "Missing extracted card template.")
            })?;
            fine_full_rgb.extend_from_slice(&bytes);
        }

        let cards_for_index = cards.clone();
        let (index, bin) = tokio::task::spawn_blocking(move || {
            let index = TemplateIndex::from_fine_rgb(cards_for_index, fine_full_rgb);
            let bin = index.to_bytes()?;
            Ok::<_, DeckVisionError>((index, bin))
        })
        .await
        .map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Failed to build template index.",
                json!({ "cause": e.to_string() }),
            )
        })??;

        write_atomic(&self.templates_path, &bin).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Failed to write template index.",
                json!({ "cause": e.to_string() }),
            )
        })?;

        let meta_json = serde_json::to_vec_pretty(&cards).map_err(|e| {
            DeckVisionError::with_details(
                "asset_fetch_failed",
                "Failed to serialize card metadata.",
                json!({ "cause": e.to_string() }),
            )
        })?;
        write_atomic(&self.metadata_path, &meta_json).map_err(|e| {
            DeckVisionError::with_details(
                "asset_fetch_failed",
                "Failed to write cached card metadata.",
                json!({ "cause": e.to_string() }),
            )
        })?;

        // Remove any legacy raw image directory left over from earlier versions.
        let legacy_images = self.cache_dir.join("images");
        if legacy_images.exists() {
            let _ = std::fs::remove_dir_all(&legacy_images);
        }

        let build_ms = round_ms(t_build.elapsed());
        let templates_version = compute_short_hash(&bin);
        let templates_bytes = bin.len();
        let changed = initial_build
            || force
            || diff.added_count > 0
            || diff.removed_count > 0
            || diff.updated_count > 0
            || prev_hash.as_deref() != Some(templates_version.as_str());

        let report = RefreshReport {
            forced: force,
            changed,
            initial_build,
            previous_templates_version: prev_hash,
            templates_bytes,
            previous_cards: previous_cards_count,
            previous_characters,
            previous_actions,
            downloaded,
            reused,
            added_count: diff.added_count,
            removed_count: diff.removed_count,
            updated_count: diff.updated_count,
            face_updated_count: diff.face_updated_count,
            metadata_updated_count: diff.metadata_updated_count,
            diff_truncated: diff.diff_truncated,
            added: diff.added,
            removed: diff.removed,
            updated: diff.updated,
            timing: RefreshTiming {
                metadata_ms,
                download_ms,
                build_ms,
                total_ms: round_ms(t_total.elapsed()),
            },
        };

        Ok(RefreshOutcome {
            cards,
            index,
            bin,
            templates_version,
            report,
        })
    }

    pub async fn load_or_refresh_template_index_with_bytes(
        &self,
    ) -> Result<(TemplateIndex, Vec<u8>), DeckVisionError> {
        if self.metadata_path.exists() && self.templates_path.exists() {
            let cards = self.load_cards_existing()?;
            let templates_path = self.templates_path.clone();
            if let Ok(Ok(pair)) = tokio::task::spawn_blocking(move || {
                load_existing_index_with_bytes(&cards, &templates_path)
            })
            .await
            {
                return Ok(pair);
            }
        }
        let outcome = self.refresh(false).await?;
        Ok((outcome.index, outcome.bin))
    }

    pub async fn load_or_refresh_template_index(&self) -> Result<TemplateIndex, DeckVisionError> {
        let (index, _bytes) = self.load_or_refresh_template_index_with_bytes().await?;
        Ok(index)
    }

    pub fn load_cached_template_index_with_bytes_sync(
        &self,
    ) -> Result<(TemplateIndex, Vec<u8>), DeckVisionError> {
        if !self.metadata_path.exists() || !self.templates_path.exists() {
            return Err(DeckVisionError::new(
                "asset_cache_not_ready",
                "Asset metadata and template cache are not ready.",
            ));
        }
        let cards = self.load_cards_existing()?;
        load_existing_index_with_bytes(&cards, &self.templates_path)
    }
}

fn load_existing_index_with_bytes(
    cards: &[CardAsset],
    templates_path: &Path,
) -> Result<(TemplateIndex, Vec<u8>), DeckVisionError> {
    let bytes = std::fs::read(templates_path).map_err(|e| {
        DeckVisionError::with_details(
            "asset_cache_invalid",
            "Template index could not be read.",
            json!({ "cause": e.to_string() }),
        )
    })?;
    let index = TemplateIndex::from_bytes(&bytes)?;
    let ids_match = index.cards.len() == cards.len()
        && index.cards.iter().zip(cards).all(|(a, b)| a.id == b.id);
    if !ids_match {
        return Err(DeckVisionError::new(
            "asset_cache_invalid",
            "Template index card IDs mismatch.",
        ));
    }
    Ok((index, bytes))
}

fn parse_cards(payload: &ApiResponse, kind: CardKind) -> Vec<CardAsset> {
    let mut out = Vec::with_capacity(payload.data.len());
    for item in &payload.data {
        let (Some(id), Some(share_id), Some(card_face)) =
            (item.id, item.share_id, item.card_face.as_ref())
        else {
            continue;
        };
        let name = item
            .name
            .clone()
            .or_else(|| item.english_name.clone())
            .unwrap_or_else(|| id.to_string());
        let english_name = item
            .english_name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| name.clone());
        out.push(CardAsset {
            id,
            share_id,
            kind,
            name,
            english_name,
            card_face: card_face.clone(),
            image_path: String::new(),
        });
    }
    out
}

async fn get_json_with_retry(
    client: &reqwest::Client,
    url: &str,
) -> Result<ApiResponse, DeckVisionError> {
    let mut last_err = String::new();
    for attempt in 0..3 {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(200 * attempt as u64)).await;
        }
        match client.get(url).send().await {
            Ok(resp) => match resp.error_for_status() {
                Ok(ok_resp) => match ok_resp.json::<ApiResponse>().await {
                    Ok(parsed) if parsed.success => return Ok(parsed),
                    Ok(_) => last_err = "unexpected asset payload shape".into(),
                    Err(e) => last_err = e.to_string(),
                },
                Err(e) => last_err = e.to_string(),
            },
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(DeckVisionError::with_details(
        "asset_fetch_failed",
        "Failed to fetch card metadata.",
        json!({ "url": url, "cause": last_err }),
    ))
}

async fn download_card_bytes(
    client: &reqwest::Client,
    endpoint: &str,
    card: &CardAsset,
) -> Result<Vec<u8>, DeckVisionError> {
    let url = format!("{endpoint}/image/raw/{}", card.card_face);
    let mut last_err = String::new();
    for attempt in 0..3 {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(200 * attempt as u64)).await;
        }
        match client.get(&url).send().await {
            Ok(resp) => match resp.error_for_status() {
                Ok(ok_resp) => match ok_resp.bytes().await {
                    Ok(bytes) => return Ok(bytes.to_vec()),
                    Err(e) => last_err = e.to_string(),
                },
                Err(e) => last_err = e.to_string(),
            },
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(DeckVisionError::with_details(
        "asset_fetch_failed",
        "Failed to download a card-face image.",
        json!({
            "url": url,
            "card_face": card.card_face,
            "cause": last_err,
        }),
    ))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

fn cards_semantically_equal(a: &[CardAsset], b: &[CardAsset]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.id == y.id
                && x.share_id == y.share_id
                && x.kind == y.kind
                && x.name == y.name
                && x.english_name == y.english_name
                && x.card_face == y.card_face
        })
}

struct CardDiff {
    added_count: usize,
    removed_count: usize,
    updated_count: usize,
    face_updated_count: usize,
    metadata_updated_count: usize,
    diff_truncated: bool,
    added: Vec<RefreshCardSummary>,
    removed: Vec<RefreshCardSummary>,
    updated: Vec<RefreshCardUpdate>,
}

fn compute_card_diff(previous: &[CardAsset], current: &[CardAsset]) -> CardDiff {
    let prev_map: HashMap<i64, &CardAsset> = previous.iter().map(|c| (c.id, c)).collect();
    let curr_ids: HashSet<i64> = current.iter().map(|c| c.id).collect();

    let mut added_count = 0usize;
    let mut removed_count = 0usize;
    let mut updated_count = 0usize;
    let mut face_updated_count = 0usize;
    let mut metadata_updated_count = 0usize;
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut updated = Vec::new();

    for card in current {
        if let Some(&old) = prev_map.get(&card.id) {
            let face_changed = old.card_face != card.card_face;
            let metadata_changed = old.name != card.name
                || old.english_name != card.english_name
                || old.share_id != card.share_id
                || old.kind != card.kind;
            if face_changed || metadata_changed {
                updated_count += 1;
                if face_changed {
                    face_updated_count += 1;
                }
                if metadata_changed {
                    metadata_updated_count += 1;
                }
                if updated.len() < MAX_DIFF_ITEMS {
                    updated.push(RefreshCardUpdate {
                        id: card.id,
                        share_id: card.share_id,
                        kind: card.kind,
                        name: card.name.clone(),
                        english_name: card.english_name.clone(),
                        card_face: card.card_face.clone(),
                        face_changed,
                        metadata_changed,
                        previous_name: (old.name != card.name).then(|| old.name.clone()),
                        previous_english_name: (old.english_name != card.english_name)
                            .then(|| old.english_name.clone()),
                        previous_card_face: face_changed.then(|| old.card_face.clone()),
                    });
                }
            }
        } else {
            added_count += 1;
            if added.len() < MAX_DIFF_ITEMS {
                added.push(RefreshCardSummary::from(card));
            }
        }
    }

    for old in previous {
        if !curr_ids.contains(&old.id) {
            removed_count += 1;
            if removed.len() < MAX_DIFF_ITEMS {
                removed.push(RefreshCardSummary::from(old));
            }
        }
    }

    let diff_truncated = added_count > MAX_DIFF_ITEMS
        || removed_count > MAX_DIFF_ITEMS
        || updated_count > MAX_DIFF_ITEMS;

    CardDiff {
        added_count,
        removed_count,
        updated_count,
        face_updated_count,
        metadata_updated_count,
        diff_truncated,
        added,
        removed,
        updated,
    }
}
