use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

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
    /// `(id, card_face)` templates are reused directly while fresh API metadata is applied.
    pub async fn refresh(
        &self,
        force: bool,
    ) -> Result<(Vec<CardAsset>, TemplateIndex, Vec<u8>), DeckVisionError> {
        std::fs::create_dir_all(&self.cache_dir).map_err(|e| {
            DeckVisionError::with_details(
                "asset_fetch_failed",
                "Failed to create asset cache directory.",
                json!({ "cause": e.to_string() }),
            )
        })?;

        let existing_index = if !force && self.templates_path.exists() {
            let path = self.templates_path.clone();
            tokio::task::spawn_blocking(move || {
                std::fs::read(&path)
                    .ok()
                    .and_then(|bytes| TemplateIndex::from_bytes(&bytes).ok())
            })
            .await
            .ok()
            .flatten()
        } else {
            None
        };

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

        let char_url = format!("{}/data/beta/CHS/characters", self.endpoint);
        let act_url = format!("{}/data/beta/CHS/entities", self.endpoint);
        let (char_res, act_res) = tokio::try_join!(
            get_json_with_retry(&client, &char_url),
            get_json_with_retry(&client, &act_url),
        )?;

        let mut cards = parse_cards(&char_res, CardKind::Character);
        cards.extend(parse_cards(&act_res, CardKind::Action));

        let existing_lookup: HashMap<(i64, &str), usize> = existing_index
            .as_ref()
            .map(|idx| {
                idx.cards
                    .iter()
                    .enumerate()
                    .map(|(i, c)| ((c.id, c.card_face.as_str()), i))
                    .collect()
            })
            .unwrap_or_default();

        let mut fine_slots: Vec<Option<Vec<u8>>> = vec![None; cards.len()];
        let mut to_fetch: Vec<(usize, CardAsset)> = Vec::new();
        for (idx, card) in cards.iter().enumerate() {
            if let Some(ref existing) = existing_index
                && let Some(&old_idx) = existing_lookup.get(&(card.id, card.card_face.as_str()))
            {
                let off = old_idx * FINE_RGB_LEN;
                fine_slots[idx] = Some(existing.fine_full_rgb[off..off + FINE_RGB_LEN].to_vec());
            } else {
                to_fetch.push((idx, card.clone()));
            }
        }
        drop(existing_lookup);
        drop(existing_index);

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

        Ok((cards, index, bin))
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
        let (_cards, index, bytes) = self.refresh(false).await?;
        Ok((index, bytes))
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
