use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use directories::ProjectDirs;
use futures::stream::{self, StreamExt};
use memmap2::Mmap;
use piovision_core::error::DeckVisionError;
use piovision_core::index::{CardAsset, CardKind, TemplateIndex};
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

pub fn safe_filename(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct AssetStore {
    pub endpoint: String,
    pub cache_dir: PathBuf,
    pub images_dir: PathBuf,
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
            images_dir: scoped_dir.join("images"),
            metadata_path: scoped_dir.join("cards.json"),
            templates_path: scoped_dir.join("templates.bin"),
            cache_dir: scoped_dir,
            endpoint,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.metadata_path.exists() && self.templates_path.exists()
    }

    pub fn info(&self) -> AssetInfo {
        let cards = self.load_cards_optional();
        let characters = cards
            .iter()
            .filter(|c| c.kind == CardKind::Character)
            .count();
        let actions = cards.iter().filter(|c| c.kind == CardKind::Action).count();
        let images_cached = std::fs::read_dir(&self.images_dir)
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|e| e.path().is_file())
                    .count()
            })
            .unwrap_or(0);
        AssetInfo {
            endpoint: self.endpoint.clone(),
            cache_dir: self.cache_dir.to_string_lossy().into_owned(),
            metadata_cached: self.metadata_path.exists(),
            templates_cached: self.templates_path.exists(),
            images_cached,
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

    pub async fn refresh(&self) -> Result<(Vec<CardAsset>, TemplateIndex), DeckVisionError> {
        std::fs::create_dir_all(&self.cache_dir).map_err(|e| {
            DeckVisionError::with_details(
                "asset_fetch_failed",
                "Failed to create asset cache directory.",
                json!({ "cause": e.to_string() }),
            )
        })?;
        std::fs::create_dir_all(&self.images_dir).map_err(|e| {
            DeckVisionError::with_details(
                "asset_fetch_failed",
                "Failed to create asset images directory.",
                json!({ "cause": e.to_string() }),
            )
        })?;

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(30))
            .pool_max_idle_per_host(32)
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

        let mut cards = parse_cards(&char_res, CardKind::Character, &self.images_dir);
        cards.extend(parse_cards(&act_res, CardKind::Action, &self.images_dir));

        let missing: Vec<CardAsset> = cards
            .iter()
            .filter(|c| !Path::new(&c.image_path).exists())
            .cloned()
            .collect();

        if !missing.is_empty() {
            let endpoint = self.endpoint.clone();
            let results: Vec<Result<(), DeckVisionError>> = stream::iter(missing.into_iter().map(|card| {
                let client = client.clone();
                let endpoint = endpoint.clone();
                async move { download_card_face(&client, &endpoint, &card).await }
            }))
            .buffer_unordered(24)
            .collect()
            .await;

            for res in results {
                res?;
            }
        }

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

        let cards_clone = cards.clone();
        let templates_path = self.templates_path.clone();
        let index = tokio::task::spawn_blocking(move || build_and_save_index(&cards_clone, &templates_path))
            .await
            .map_err(|e| {
                DeckVisionError::with_details(
                    "asset_cache_invalid",
                    "Template build task panicked.",
                    json!({ "cause": e.to_string() }),
                )
            })??;

        Ok((cards, index))
    }

    pub async fn load_or_refresh_template_index(&self) -> Result<TemplateIndex, DeckVisionError> {
        if !self.metadata_path.exists() {
            let (_cards, index) = self.refresh().await?;
            return Ok(index);
        }
        let cards = self.load_cards_existing()?;
        if !self.templates_path.exists() {
            let templates_path = self.templates_path.clone();
            return tokio::task::spawn_blocking(move || build_and_save_index(&cards, &templates_path))
                .await
                .map_err(|e| {
                    DeckVisionError::with_details(
                        "asset_cache_invalid",
                        "Template build task failed.",
                        json!({ "cause": e.to_string() }),
                    )
                })?;
        }
        let templates_path = self.templates_path.clone();
        tokio::task::spawn_blocking(move || load_or_rebuild_index(&cards, &templates_path))
            .await
            .map_err(|e| {
                DeckVisionError::with_details(
                    "asset_cache_invalid",
                    "Template load task failed.",
                    json!({ "cause": e.to_string() }),
                )
            })?
    }

    pub fn load_template_index_sync(&self) -> Result<TemplateIndex, DeckVisionError> {
        if !self.metadata_path.exists() {
            let rt = tokio::runtime::Runtime::new().map_err(|e| {
                DeckVisionError::with_details(
                    "asset_fetch_failed",
                    "Failed to create async runtime.",
                    json!({ "cause": e.to_string() }),
                )
            })?;
            let (_cards, index) = rt.block_on(self.refresh())?;
            return Ok(index);
        }
        let cards = self.load_cards_existing()?;
        load_or_rebuild_index(&cards, &self.templates_path)
    }
}

fn load_or_rebuild_index(
    cards: &[CardAsset],
    templates_path: &Path,
) -> Result<TemplateIndex, DeckVisionError> {
    if templates_path.exists()
        && let Ok(file) = File::open(templates_path)
        && let Ok(mmap) = unsafe { Mmap::map(&file) }
        && let Ok(index) = TemplateIndex::from_bytes(&mmap)
    {
        let ids_match = index.cards.len() == cards.len()
            && index.cards.iter().zip(cards).all(|(a, b)| a.id == b.id);
        if ids_match {
            return Ok(index);
        }
    }
    build_and_save_index(cards, templates_path)
}

fn build_and_save_index(
    cards: &[CardAsset],
    templates_path: &Path,
) -> Result<TemplateIndex, DeckVisionError> {
    let mut items = Vec::with_capacity(cards.len());
    for card in cards {
        let bytes = std::fs::read(&card.image_path).map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "A cached card-face image is unreadable; refresh assets.",
                json!({
                    "card_face": card.card_face,
                    "path": card.image_path,
                    "cause": e.to_string(),
                }),
            )
        })?;
        items.push((card.clone(), bytes));
    }

    let index = TemplateIndex::build_from_encoded_cards(&items)?;
    let bin = index.to_bytes()?;
    write_atomic(templates_path, &bin).map_err(|e| {
        DeckVisionError::with_details(
            "asset_cache_invalid",
            "Failed to write template index.",
            json!({ "cause": e.to_string() }),
        )
    })?;
    Ok(index)
}

fn parse_cards(payload: &ApiResponse, kind: CardKind, images_dir: &Path) -> Vec<CardAsset> {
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
        let image_path = images_dir.join(format!("{}.img", safe_filename(card_face)));
        out.push(CardAsset {
            id,
            share_id,
            kind,
            name,
            card_face: card_face.clone(),
            image_path: image_path.to_string_lossy().into_owned(),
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

async fn download_card_face(
    client: &reqwest::Client,
    endpoint: &str,
    card: &CardAsset,
) -> Result<(), DeckVisionError> {
    let url = format!("{endpoint}/image/raw/{}", card.card_face);
    let mut last_err = String::new();
    for attempt in 0..3 {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(200 * attempt as u64)).await;
        }
        match client.get(&url).send().await {
            Ok(resp) => match resp.error_for_status() {
                Ok(ok_resp) => match ok_resp.bytes().await {
                    Ok(bytes) => {
                        write_atomic(Path::new(&card.image_path), &bytes).map_err(|e| {
                            DeckVisionError::with_details(
                                "asset_fetch_failed",
                                "Failed to write card-face image.",
                                json!({ "path": card.image_path, "cause": e.to_string() }),
                            )
                        })?;
                        return Ok(());
                    }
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
