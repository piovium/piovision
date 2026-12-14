use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use arc_swap::ArcSwap;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use piovision_core::error::DeckVisionError;
use piovision_core::index::{CardKind, TemplateIndex};
use piovision_core::recognize::{RecognitionTiming, recognize_image_bytes};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::{Mutex, Semaphore};
use tower_http::compression::CompressionLayer;
use tower_http::compression::predicate::{DefaultPredicate, NotForContentType, Predicate};

const INDEX_HTML: &str = include_str!("../web/index.html");
const WORKER_JS: &str = include_str!("../web/worker.js");
#[cfg(has_wasm_bundle)]
const WASM_JS: &str = include_str!("../web/pkg/piovision_wasm.js");
#[cfg(has_wasm_bundle)]
const WASM_BG: &[u8] = include_bytes!("../web/pkg/piovision_wasm_bg.wasm");
const FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0071E3"/><stop offset="100%" stop-color="#5E5CE6"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="url(#g)"/><rect x="14" y="12" width="24" height="36" rx="5" fill="none" stroke="#fff" stroke-width="3.5"/><path d="M26 20h18a5 5 0 0 1 5 5v22a5 5 0 0 1-5 5H27" fill="none" stroke="#fff" stroke-width="3.5" stroke-linecap="round"/></svg>"##;

const REVALIDATE_CACHE_CONTROL: &str = "no-cache";
const IMMUTABLE_CACHE_CONTROL: &str = "public, max-age=31536000, immutable";
const NO_STORE_CACHE_CONTROL: &str = "no-store";

fn compute_hash(bytes: &[u8]) -> String {
    crate::assets::compute_short_hash(bytes)
}

fn format_etag(hash: &str) -> String {
    format!("\"{hash}\"")
}

fn wasm_js_hash() -> &'static str {
    #[cfg(has_wasm_bundle)]
    {
        static HASH: OnceLock<String> = OnceLock::new();
        HASH.get_or_init(|| compute_hash(WASM_JS.as_bytes()))
    }
    #[cfg(not(has_wasm_bundle))]
    {
        "unbuilt"
    }
}

fn wasm_bg_hash() -> &'static str {
    #[cfg(has_wasm_bundle)]
    {
        static HASH: OnceLock<String> = OnceLock::new();
        HASH.get_or_init(|| compute_hash(WASM_BG))
    }
    #[cfg(not(has_wasm_bundle))]
    {
        "unbuilt"
    }
}

fn favicon_hash() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| compute_hash(FAVICON_SVG.as_bytes()))
}

fn rendered_worker_js() -> &'static str {
    static RENDERED: OnceLock<String> = OnceLock::new();
    RENDERED.get_or_init(|| {
        WORKER_JS
            .replace("__WASM_JS_HASH__", wasm_js_hash())
            .replace("__WASM_BG_HASH__", wasm_bg_hash())
    })
}

fn worker_hash() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| compute_hash(rendered_worker_js().as_bytes()))
}

fn rendered_index_html() -> &'static str {
    static RENDERED: OnceLock<String> = OnceLock::new();
    RENDERED.get_or_init(|| {
        INDEX_HTML
            .replace("__FAVICON_HASH__", favicon_hash())
            .replace("__WORKER_HASH__", worker_hash())
    })
}

fn index_etag() -> &'static str {
    static ETAG: OnceLock<String> = OnceLock::new();
    ETAG.get_or_init(|| format_etag(&compute_hash(rendered_index_html().as_bytes())))
}

fn favicon_etag() -> &'static str {
    static ETAG: OnceLock<String> = OnceLock::new();
    ETAG.get_or_init(|| format_etag(favicon_hash()))
}

fn worker_etag() -> &'static str {
    static ETAG: OnceLock<String> = OnceLock::new();
    ETAG.get_or_init(|| format_etag(worker_hash()))
}

#[cfg(has_wasm_bundle)]
fn wasm_js_etag() -> &'static str {
    static ETAG: OnceLock<String> = OnceLock::new();
    ETAG.get_or_init(|| format_etag(wasm_js_hash()))
}

#[cfg(has_wasm_bundle)]
fn wasm_bg_etag() -> &'static str {
    static ETAG: OnceLock<String> = OnceLock::new();
    ETAG.get_or_init(|| format_etag(wasm_bg_hash()))
}

fn if_none_match_hits(headers: &HeaderMap, etag: &str) -> bool {
    headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            raw.split(',').any(|candidate| {
                let c = candidate.trim();
                c == "*" || c == etag || c.strip_prefix("W/") == Some(etag)
            })
        })
}

use crate::assets::{AssetInfo, AssetStore, RefreshReport};

pub const DEFAULT_MAX_UPLOAD_BYTES: usize = 20 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ServerSettings {
    pub endpoint: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub max_upload_bytes: usize,
}

impl ServerSettings {
    pub fn store(&self) -> AssetStore {
        AssetStore::new(self.endpoint.as_deref(), self.cache_dir.as_deref())
    }
}

pub fn read_max_upload_bytes() -> usize {
    std::env::var("DECK_VISION_MAX_UPLOAD_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MAX_UPLOAD_BYTES)
}

pub struct LoadedTemplates {
    pub index: Arc<TemplateIndex>,
    pub raw_bytes: Bytes,
    pub hash: String,
    pub characters: usize,
    pub actions: usize,
}

impl LoadedTemplates {
    pub fn from_index_and_bytes(index: Arc<TemplateIndex>, bytes: Vec<u8>) -> Self {
        let hash = compute_hash(&bytes);
        let characters = index
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::Character)
            .count();
        let actions = index.cards.len().saturating_sub(characters);
        Self {
            index,
            raw_bytes: Bytes::from(bytes),
            hash,
            characters,
            actions,
        }
    }

    #[cfg(test)]
    pub fn from_index(index: Arc<TemplateIndex>) -> Self {
        let bytes = index.to_bytes().unwrap_or_default();
        Self::from_index_and_bytes(index, bytes)
    }

    fn asset_info(&self, store: &AssetStore) -> AssetInfo {
        AssetInfo {
            endpoint: store.endpoint.clone(),
            cache_dir: store.cache_dir.to_string_lossy().into_owned(),
            metadata_cached: true,
            templates_cached: true,
            images_cached: self.index.cards.len(),
            characters: self.characters,
            actions: self.actions,
        }
    }
}

fn empty_asset_info(store: &AssetStore) -> AssetInfo {
    AssetInfo {
        endpoint: store.endpoint.clone(),
        cache_dir: store.cache_dir.to_string_lossy().into_owned(),
        metadata_cached: false,
        templates_cached: false,
        images_cached: 0,
        characters: 0,
        actions: 0,
    }
}

fn default_recognize_permits() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 4)
}

#[derive(Clone)]
pub struct AppState {
    pub settings: ServerSettings,
    pub loaded: Arc<ArcSwap<Option<Arc<LoadedTemplates>>>>,
    pub asset_lock: Arc<Mutex<()>>,
    pub recognize_semaphore: Arc<Semaphore>,
}

#[derive(Serialize)]
struct HealthResponse {
    ok: bool,
}

#[derive(Serialize)]
struct ReadyResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    templates_version: Option<String>,
    #[serde(flatten)]
    info: AssetInfo,
}

#[derive(Serialize)]
struct RefreshResponse {
    ok: bool,
    cards: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    templates_version: Option<String>,
    #[serde(flatten)]
    info: AssetInfo,
    #[serde(flatten)]
    report: RefreshReport,
}

#[derive(Serialize)]
struct AssetsInfoResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    templates_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    templates_bytes: Option<usize>,
    #[serde(flatten)]
    info: AssetInfo,
}

#[derive(Debug, Default, Deserialize)]
struct RecognizeQuery {
    details: Option<String>,
}

impl RecognizeQuery {
    fn wants_details(&self) -> bool {
        matches!(
            self.details.as_deref().map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "on")
        )
    }
}

#[derive(Debug, Default, Deserialize)]
struct RefreshQuery {
    force: Option<String>,
}

impl RefreshQuery {
    fn wants_force(&self) -> bool {
        matches!(
            self.force.as_deref().map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "on")
        )
    }
}

#[derive(Serialize)]
struct CardDetail {
    id: i64,
    name: String,
    english_name: String,
    card_face: String,
    image_url: String,
}

#[derive(Serialize)]
struct DetailedRecognitionResponse {
    characters: Vec<i64>,
    cards: Vec<i64>,
    code: String,
    character_details: Vec<CardDetail>,
    card_details: Vec<CardDetail>,
    timing: RecognitionTiming,
}

#[cfg(test)]
pub fn create_app(settings: ServerSettings) -> Router {
    build_router(settings, false)
}

pub fn create_app_for_server(settings: ServerSettings) -> Router {
    build_router(settings, true)
}

fn build_router(settings: ServerSettings, warmup_if_missing: bool) -> Router {
    let initial_loaded = {
        let store = settings.store();
        match store.load_cached_template_index_with_bytes_sync() {
            Ok((idx, bytes)) => Some(Arc::new(LoadedTemplates::from_index_and_bytes(
                Arc::new(idx),
                bytes,
            ))),
            Err(_) => None,
        }
    };

    let state = AppState {
        settings: settings.clone(),
        loaded: Arc::new(ArcSwap::from_pointee(initial_loaded)),
        asset_lock: Arc::new(Mutex::new(())),
        recognize_semaphore: Arc::new(Semaphore::new(default_recognize_permits())),
    };

    if warmup_if_missing && state.loaded.load().is_none() {
        spawn_background_warmup(state.clone());
    }

    let compression = CompressionLayer::new().compress_when(
        DefaultPredicate::new().and(NotForContentType::new("application/octet-stream")),
    );

    Router::new()
        .route("/", get(index_page))
        .route("/worker.js", get(worker_js))
        .route("/assets/{hash}/worker.js", get(worker_js_versioned))
        .route("/pkg/piovision_wasm.js", get(wasm_js))
        .route("/assets/{hash}/piovision_wasm.js", get(wasm_js_versioned))
        .route("/pkg/piovision_wasm_bg.wasm", get(wasm_bg))
        .route("/assets/{hash}/piovision_wasm_bg.wasm", get(wasm_bg_versioned))
        .route("/favicon.svg", get(favicon_svg))
        .route("/assets/{hash}/favicon.svg", get(favicon_svg_versioned))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/v1/assets", get(assets_info))
        .route("/v1/assets/refresh", post(assets_refresh))
        .route("/v1/templates.bin", get(templates_bin))
        .route("/v1/templates/{hash}/templates.bin", get(templates_bin_versioned))
        .route(
            "/v1/recognize",
            post(recognize_handler)
                .layer(DefaultBodyLimit::max(settings.max_upload_bytes + 512 * 1024)),
        )
        .layer(compression)
        .with_state(state)
}

fn spawn_background_warmup(state: AppState) {
    tokio::spawn(async move {
        if let Err(err) = ensure_loaded(&state).await {
            eprintln!("background asset warmup failed: {err}");
        }
    });
}

fn not_modified_response(etag: &str, cache_control: &'static str) -> Response {
    let etag_val = HeaderValue::from_str(etag).expect("valid etag header");
    let cc_val = HeaderValue::from_static(cache_control);
    let vary_val = HeaderValue::from_static("Accept-Encoding");
    let nosniff_val = HeaderValue::from_static("nosniff");
    (
        StatusCode::NOT_MODIFIED,
        [
            (header::ETAG, etag_val),
            (header::CACHE_CONTROL, cc_val),
            (header::VARY, vary_val),
            (header::X_CONTENT_TYPE_OPTIONS, nosniff_val),
        ],
    )
        .into_response()
}

fn serve_cached_asset(
    req_headers: &HeaderMap,
    content_type: &'static str,
    cache_control: &'static str,
    etag: &str,
    body: impl Into<axum::body::Body>,
) -> Response {
    if if_none_match_hits(req_headers, etag) {
        return not_modified_response(etag, cache_control);
    }

    let etag_val = HeaderValue::from_str(etag).expect("valid etag header");
    let cc_val = HeaderValue::from_static(cache_control);
    let vary_val = HeaderValue::from_static("Accept-Encoding");
    let nosniff_val = HeaderValue::from_static("nosniff");

    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static(content_type)),
            (header::CACHE_CONTROL, cc_val),
            (header::ETAG, etag_val),
            (header::VARY, vary_val),
            (header::X_CONTENT_TYPE_OPTIONS, nosniff_val),
        ],
        body.into(),
    )
        .into_response()
}

fn not_found_no_store(msg: &'static str) -> Response {
    (
        StatusCode::NOT_FOUND,
        [
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(NO_STORE_CACHE_CONTROL),
            ),
            (
                header::X_CONTENT_TYPE_OPTIONS,
                HeaderValue::from_static("nosniff"),
            ),
        ],
        msg,
    )
        .into_response()
}

async fn index_page(headers: HeaderMap) -> Response {
    serve_cached_asset(
        &headers,
        "text/html; charset=utf-8",
        REVALIDATE_CACHE_CONTROL,
        index_etag(),
        rendered_index_html(),
    )
}

async fn worker_js(headers: HeaderMap) -> Response {
    serve_cached_asset(
        &headers,
        "application/javascript; charset=utf-8",
        REVALIDATE_CACHE_CONTROL,
        worker_etag(),
        rendered_worker_js(),
    )
}

async fn worker_js_versioned(Path(hash): Path<String>, headers: HeaderMap) -> Response {
    if hash != worker_hash() {
        return not_found_no_store("Worker asset version not found");
    }
    serve_cached_asset(
        &headers,
        "application/javascript; charset=utf-8",
        IMMUTABLE_CACHE_CONTROL,
        worker_etag(),
        rendered_worker_js(),
    )
}

async fn wasm_js(headers: HeaderMap) -> Response {
    #[cfg(has_wasm_bundle)]
    {
        serve_cached_asset(
            &headers,
            "application/javascript; charset=utf-8",
            REVALIDATE_CACHE_CONTROL,
            wasm_js_etag(),
            WASM_JS,
        )
    }
    #[cfg(not(has_wasm_bundle))]
    {
        let _ = headers;
        not_found_no_store("WASM bundle not built")
    }
}

async fn wasm_js_versioned(Path(hash): Path<String>, headers: HeaderMap) -> Response {
    #[cfg(has_wasm_bundle)]
    {
        if hash != wasm_js_hash() {
            return not_found_no_store("WASM JS asset version not found");
        }
        serve_cached_asset(
            &headers,
            "application/javascript; charset=utf-8",
            IMMUTABLE_CACHE_CONTROL,
            wasm_js_etag(),
            WASM_JS,
        )
    }
    #[cfg(not(has_wasm_bundle))]
    {
        let _ = (hash, headers);
        not_found_no_store("WASM bundle not built")
    }
}

async fn wasm_bg(headers: HeaderMap) -> Response {
    #[cfg(has_wasm_bundle)]
    {
        serve_cached_asset(
            &headers,
            "application/wasm",
            REVALIDATE_CACHE_CONTROL,
            wasm_bg_etag(),
            WASM_BG,
        )
    }
    #[cfg(not(has_wasm_bundle))]
    {
        let _ = headers;
        not_found_no_store("WASM bundle not built")
    }
}

async fn wasm_bg_versioned(Path(hash): Path<String>, headers: HeaderMap) -> Response {
    #[cfg(has_wasm_bundle)]
    {
        if hash != wasm_bg_hash() {
            return not_found_no_store("WASM binary asset version not found");
        }
        serve_cached_asset(
            &headers,
            "application/wasm",
            IMMUTABLE_CACHE_CONTROL,
            wasm_bg_etag(),
            WASM_BG,
        )
    }
    #[cfg(not(has_wasm_bundle))]
    {
        let _ = (hash, headers);
        not_found_no_store("WASM bundle not built")
    }
}

async fn favicon_svg(headers: HeaderMap) -> Response {
    serve_cached_asset(
        &headers,
        "image/svg+xml",
        REVALIDATE_CACHE_CONTROL,
        favicon_etag(),
        FAVICON_SVG,
    )
}

async fn favicon_svg_versioned(Path(hash): Path<String>, headers: HeaderMap) -> Response {
    let cache_control = if hash == favicon_hash() {
        IMMUTABLE_CACHE_CONTROL
    } else {
        REVALIDATE_CACHE_CONTROL
    };
    serve_cached_asset(
        &headers,
        "image/svg+xml",
        cache_control,
        favicon_etag(),
        FAVICON_SVG,
    )
}

async fn templates_bin(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let loaded = match ensure_loaded(&state).await {
        Ok(l) => l,
        Err(err) => return error_response(err),
    };

    let etag = format_etag(&loaded.hash);
    serve_cached_asset(
        &headers,
        "application/octet-stream",
        REVALIDATE_CACHE_CONTROL,
        &etag,
        loaded.raw_bytes.clone(),
    )
}

fn templates_redirect_response(hash: &str) -> Response {
    let location = HeaderValue::from_str(&format!("/v1/templates/{hash}/templates.bin"))
        .expect("valid redirect location header");
    (
        StatusCode::TEMPORARY_REDIRECT,
        [
            (header::LOCATION, location),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(NO_STORE_CACHE_CONTROL),
            ),
            (
                header::X_CONTENT_TYPE_OPTIONS,
                HeaderValue::from_static("nosniff"),
            ),
        ],
    )
        .into_response()
}

async fn templates_bin_versioned(
    Path(hash): Path<String>,
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    let loaded = match ensure_loaded(&state).await {
        Ok(l) => l,
        Err(err) => return error_response(err),
    };

    if hash != loaded.hash {
        return templates_redirect_response(&loaded.hash);
    }

    let etag = format_etag(&loaded.hash);
    serve_cached_asset(
        &headers,
        "application/octet-stream",
        IMMUTABLE_CACHE_CONTROL,
        &etag,
        loaded.raw_bytes.clone(),
    )
}

fn no_store_json<T: Serialize>(status: StatusCode, payload: &T) -> Response {
    (
        status,
        [
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(NO_STORE_CACHE_CONTROL),
            ),
            (
                header::X_CONTENT_TYPE_OPTIONS,
                HeaderValue::from_static("nosniff"),
            ),
        ],
        Json(payload),
    )
        .into_response()
}

fn error_response(err: DeckVisionError) -> Response {
    let status = StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    no_store_json(status, &err)
}

async fn healthz() -> Response {
    no_store_json(StatusCode::OK, &HealthResponse { ok: true })
}

async fn readyz(State(state): State<AppState>) -> Response {
    let store = state.settings.store();
    if let Some(loaded) = state.loaded.load().as_ref() {
        let info = loaded.asset_info(&store);
        return no_store_json(
            StatusCode::OK,
            &ReadyResponse {
                ok: true,
                templates_version: Some(loaded.hash.clone()),
                info,
            },
        );
    }
    let info = empty_asset_info(&store);
    error_response(DeckVisionError::with_details(
        "asset_cache_not_ready",
        "Asset metadata and template cache are not ready.",
        json!({
            "ok": false,
            "endpoint": info.endpoint,
            "cache_dir": info.cache_dir,
            "metadata_cached": info.metadata_cached,
            "templates_cached": info.templates_cached,
            "images_cached": info.images_cached,
            "characters": info.characters,
            "actions": info.actions,
        }),
    ))
}

async fn assets_info(State(state): State<AppState>) -> Response {
    let store = state.settings.store();
    if let Some(loaded) = state.loaded.load().as_ref() {
        no_store_json(
            StatusCode::OK,
            &AssetsInfoResponse {
                templates_version: Some(loaded.hash.clone()),
                templates_bytes: Some(loaded.raw_bytes.len()),
                info: loaded.asset_info(&store),
            },
        )
    } else {
        no_store_json(
            StatusCode::OK,
            &AssetsInfoResponse {
                templates_version: None,
                templates_bytes: None,
                info: empty_asset_info(&store),
            },
        )
    }
}

async fn assets_refresh(
    State(state): State<AppState>,
    Query(query): Query<RefreshQuery>,
) -> Response {
    let _guard = state.asset_lock.lock().await;
    let store = state.settings.store();
    let prev_loaded_hash = state.loaded.load().as_ref().as_ref().map(|l| l.hash.clone());
    match store.refresh(query.wants_force()).await {
        Ok(mut outcome) => {
            if outcome.report.previous_templates_version.is_none()
                && let Some(prev) = prev_loaded_hash
            {
                outcome.report.changed |= prev != outcome.templates_version;
                outcome.report.previous_templates_version = Some(prev);
            }
            let loaded = Arc::new(LoadedTemplates::from_index_and_bytes(
                Arc::new(outcome.index),
                outcome.bin,
            ));
            let templates_version = Some(loaded.hash.clone());
            let info = loaded.asset_info(&store);
            state.loaded.store(Arc::new(Some(loaded)));
            no_store_json(
                StatusCode::OK,
                &RefreshResponse {
                    ok: true,
                    cards: outcome.cards.len(),
                    templates_version,
                    info,
                    report: outcome.report,
                },
            )
        }
        Err(err) => error_response(err),
    }
}

async fn ensure_loaded(state: &AppState) -> Result<Arc<LoadedTemplates>, DeckVisionError> {
    if let Some(loaded) = state.loaded.load().as_ref() {
        return Ok(Arc::clone(loaded));
    }
    let _guard = state.asset_lock.lock().await;
    if let Some(loaded) = state.loaded.load().as_ref() {
        return Ok(Arc::clone(loaded));
    }
    let store = state.settings.store();
    let (idx, bytes) = store.load_or_refresh_template_index_with_bytes().await?;
    let loaded = Arc::new(LoadedTemplates::from_index_and_bytes(Arc::new(idx), bytes));
    state.loaded.store(Arc::new(Some(Arc::clone(&loaded))));
    Ok(loaded)
}

async fn recognize_handler(
    State(state): State<AppState>,
    Query(query): Query<RecognizeQuery>,
    mut multipart: Multipart,
) -> Response {
    let max_bytes = state.settings.max_upload_bytes;
    let mut image_bytes: Option<Vec<u8>> = None;

    loop {
        match multipart.next_field().await {
            Ok(Some(mut field)) => {
                if field.name() != Some("image") {
                    continue;
                }
                let mut buf = Vec::new();
                loop {
                    match field.chunk().await {
                        Ok(Some(chunk)) => {
                            if buf.len() + chunk.len() > max_bytes {
                                return error_response(DeckVisionError::with_details(
                                    "upload_too_large",
                                    "Uploaded image exceeds the configured size limit.",
                                    json!({ "max_bytes": max_bytes }),
                                ));
                            }
                            buf.extend_from_slice(&chunk);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            return error_response(DeckVisionError::with_details(
                                "upload_read_failed",
                                "Uploaded image could not be read.",
                                json!({ "cause": e.to_string() }),
                            ));
                        }
                    }
                }
                image_bytes = Some(buf);
                break;
            }
            Ok(None) => break,
            Err(e) => {
                return error_response(DeckVisionError::with_details(
                    "upload_read_failed",
                    "Uploaded image could not be read.",
                    json!({ "cause": e.to_string() }),
                ));
            }
        }
    }

    let Some(bytes) = image_bytes else {
        return error_response(DeckVisionError::new(
            "empty_upload",
            "Uploaded image is missing.",
        ));
    };
    if bytes.is_empty() {
        return error_response(DeckVisionError::new(
            "empty_upload",
            "Uploaded image is empty.",
        ));
    }

    let loaded = match ensure_loaded(&state).await {
        Ok(l) => l,
        Err(err) => return error_response(err),
    };

    let _permit = match state.recognize_semaphore.clone().acquire_owned().await {
        Ok(p) => p,
        Err(e) => {
            return error_response(DeckVisionError::with_details(
                "internal_server_error",
                "Recognition queue unavailable.",
                json!({ "cause": e.to_string() }),
            ));
        }
    };

    let index_for_run = Arc::clone(&loaded.index);
    let result = tokio::task::spawn_blocking(move || recognize_image_bytes(&bytes, &index_for_run)).await;
    drop(_permit);
    match result {
        Ok(Ok((output, timing))) => {
            if query.wants_details() {
                let endpoint = state.settings.store().endpoint;
                let to_detail = |id: i64| -> CardDetail {
                    if let Some(card) = loaded.index.card_by_id(id) {
                        let english_name = if card.english_name.is_empty() {
                            card.name.clone()
                        } else {
                            card.english_name.clone()
                        };
                        CardDetail {
                            id,
                            name: card.name.clone(),
                            english_name,
                            card_face: card.card_face.clone(),
                            image_url: format!("{endpoint}/image/raw/{}", card.card_face),
                        }
                    } else {
                        CardDetail {
                            id,
                            name: id.to_string(),
                            english_name: id.to_string(),
                            card_face: String::new(),
                            image_url: String::new(),
                        }
                    }
                };
                let character_details = output.characters.iter().copied().map(to_detail).collect();
                let card_details = output.cards.iter().copied().map(to_detail).collect();
                no_store_json(
                    StatusCode::OK,
                    &DetailedRecognitionResponse {
                        characters: output.characters,
                        cards: output.cards,
                        code: output.code,
                        character_details,
                        card_details,
                        timing,
                    },
                )
            } else {
                no_store_json(StatusCode::OK, &output)
            }
        }
        Ok(Err(err)) => error_response(err),
        Err(e) => error_response(DeckVisionError::with_details(
            "internal_server_error",
            "Unexpected server error.",
            json!({ "cause": e.to_string() }),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use piovision_core::image_io::RgbImage;
    use piovision_core::index::{CardAsset, CardKind};
    use serde_json::Value;
    use tempfile::TempDir;
    use tower::ServiceExt;

    fn multipart_body(boundary: &str, field_name: &str, filename: &str, payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(payload);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        body
    }

    #[tokio::test]
    async fn health_ready_and_assets_status() {
        let tmp = TempDir::new().unwrap();
        let app = create_app(ServerSettings {
            endpoint: Some("https://example.test/api".into()),
            cache_dir: Some(tmp.path().to_path_buf()),
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
        });

        let res = app
            .clone()
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");
        assert_eq!(res.headers().get(header::VARY).unwrap(), "Accept-Encoding");
        assert_eq!(res.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(), "nosniff");
        let etag = res.headers().get(header::ETAG).unwrap().to_str().unwrap().to_owned();
        let html = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(html.contains("Piovision"));
        let w_hash = worker_hash();
        let f_hash = favicon_hash();
        assert!(html.contains(&format!("/assets/{w_hash}/worker.js")));
        assert!(html.contains(&format!("/assets/{f_hash}/favicon.svg")));
        assert!(!html.contains("__WORKER_HASH__"));
        assert!(!html.contains("__FAVICON_HASH__"));

        let res_304 = app
            .clone()
            .oneshot(
                Request::get("/")
                    .header(header::IF_NONE_MATCH, &etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(res_304.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");

        let res_fav = app
            .clone()
            .oneshot(Request::get("/favicon.svg").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res_fav.status(), StatusCode::OK);
        assert_eq!(res_fav.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");

        let res_fav_v = app
            .clone()
            .oneshot(
                Request::get(format!("/assets/{f_hash}/favicon.svg"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_fav_v.status(), StatusCode::OK);
        assert_eq!(
            res_fav_v.headers().get(header::CACHE_CONTROL).unwrap(),
            "public, max-age=31536000, immutable"
        );

        let res_fav_stale = app
            .clone()
            .oneshot(
                Request::get("/assets/stale000/favicon.svg")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_fav_stale.status(), StatusCode::OK);
        assert_eq!(
            res_fav_stale.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-cache"
        );

        let res_worker = app
            .clone()
            .oneshot(Request::get("/worker.js").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res_worker.status(), StatusCode::OK);
        assert_eq!(res_worker.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");
        assert!(
            res_worker
                .headers()
                .get(header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap()
                .contains("javascript")
        );

        let res_worker_v = app
            .clone()
            .oneshot(
                Request::get(format!("/assets/{w_hash}/worker.js"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_worker_v.status(), StatusCode::OK);
        assert_eq!(
            res_worker_v.headers().get(header::CACHE_CONTROL).unwrap(),
            "public, max-age=31536000, immutable"
        );
        let w_etag = res_worker_v
            .headers()
            .get(header::ETAG)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let worker_body =
            String::from_utf8(res_worker_v.into_body().collect().await.unwrap().to_bytes().to_vec())
                .unwrap();
        assert!(!worker_body.contains("__WASM_JS_HASH__"));
        assert!(!worker_body.contains("__WASM_BG_HASH__"));

        let res_worker_v_304 = app
            .clone()
            .oneshot(
                Request::get(format!("/assets/{w_hash}/worker.js"))
                    .header(header::IF_NONE_MATCH, &w_etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_worker_v_304.status(), StatusCode::NOT_MODIFIED);

        let res_worker_stale = app
            .clone()
            .oneshot(
                Request::get("/assets/stale000/worker.js")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_worker_stale.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            res_worker_stale.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );

        let res = app
            .clone()
            .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CACHE_CONTROL).unwrap(), "no-store");
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body, json!({ "ok": true }));

        let res = app
            .clone()
            .oneshot(Request::get("/readyz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(res.headers().get(header::CACHE_CONTROL).unwrap(), "no-store");
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"], "asset_cache_not_ready");

        let res = app
            .oneshot(Request::get("/v1/assets").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CACHE_CONTROL).unwrap(), "no-store");
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["endpoint"], "https://example.test/api");
    }

    #[tokio::test]
    async fn recognize_rejects_empty_and_oversized_and_bad_images() {
        let tmp = TempDir::new().unwrap();
        let app = create_app(ServerSettings {
            endpoint: Some("https://example.test/api".into()),
            cache_dir: Some(tmp.path().to_path_buf()),
            max_upload_bytes: 10,
        });

        // Empty
        let boundary = "BOUNDARY123";
        let req = Request::post("/v1/recognize")
            .header("content-type", format!("multipart/form-data; boundary={boundary}"))
            .body(Body::from(multipart_body(boundary, "image", "deck.png", b"")))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"], "empty_upload");

        // Oversized
        let req = Request::post("/v1/recognize")
            .header("content-type", format!("multipart/form-data; boundary={boundary}"))
            .body(Body::from(multipart_body(boundary, "image", "deck.png", b"0123456789abcdef")))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"], "upload_too_large");

        // Bad image with pre-loaded index
        let card = CardAsset {
            id: 1,
            share_id: 1,
            kind: CardKind::Character,
            name: "A".into(),
            english_name: "A".into(),
            card_face: "A".into(),
            image_path: "A.png".into(),
        };
        let index = Arc::new(TemplateIndex::build_from_images(&[(
            card,
            RgbImage::new(70, 120, vec![100u8; 70 * 120 * 3]),
        )]));
        let state = AppState {
            settings: ServerSettings {
                endpoint: Some("https://example.test/api".into()),
                cache_dir: Some(tmp.path().to_path_buf()),
                max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
            },
            loaded: Arc::new(ArcSwap::from_pointee(Some(Arc::new(
                LoadedTemplates::from_index(index),
            )))),
            asset_lock: Arc::new(Mutex::new(())),
            recognize_semaphore: Arc::new(Semaphore::new(2)),
        };
        let app_with_idx = Router::new()
            .route("/v1/recognize", post(recognize_handler))
            .with_state(state.clone());
        let req = Request::post("/v1/recognize")
            .header("content-type", format!("multipart/form-data; boundary={boundary}"))
            .body(Body::from(multipart_body(boundary, "image", "deck.png", b"not-an-image")))
            .unwrap();
        let res = app_with_idx.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"], "image_read_failed");
    }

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
                } else if (x as i32 - 35).abs() <= 14 && (y as i32 - 60).abs() <= 20 {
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

    #[tokio::test]
    async fn recognize_details_returns_cards_and_timing() {
        let tmp = TempDir::new().unwrap();
        let mut specs = Vec::new();
        for i in 0..33u32 {
            let kind = if i < 3 { CardKind::Character } else { CardKind::Action };
            let color = [
                ((30 + i * 17) % 220) as u8,
                ((80 + i * 29) % 220) as u8,
                ((150 + i * 43) % 220) as u8,
            ];
            let card = CardAsset {
                id: 100 + i as i64,
                share_id: (1 + i) as u16,
                kind,
                name: format!("Card {i}"),
                english_name: format!("EN Card {i}"),
                card_face: format!("Face_{i}"),
                image_path: format!("Face_{i}.png"),
            };
            specs.push((card, make_synthetic_card(color, i as u8)));
        }
        let index = Arc::new(TemplateIndex::build_from_images(&specs));

        let cw = 620u32;
        let ch = 900u32;
        let mut canvas = RgbImage::new(cw, ch, vec![245u8; (cw * ch * 3) as usize]);
        let mut positions = Vec::new();
        for i in 0..3u32 {
            positions.push((120 + i * 120, 30, i as usize));
        }
        for i in 0..30u32 {
            positions.push((30 + (i % 6) * 92, 190 + (i / 6) * 130, (3 + i) as usize));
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

        let state = AppState {
            settings: ServerSettings {
                endpoint: Some("https://example.test/api".into()),
                cache_dir: Some(tmp.path().to_path_buf()),
                max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
            },
            loaded: Arc::new(ArcSwap::from_pointee(Some(Arc::new(
                LoadedTemplates::from_index(index),
            )))),
            asset_lock: Arc::new(Mutex::new(())),
            recognize_semaphore: Arc::new(Semaphore::new(2)),
        };
        let compression = CompressionLayer::new().compress_when(
            DefaultPredicate::new().and(NotForContentType::new("application/octet-stream")),
        );
        let app = Router::new()
            .route("/", get(index_page))
            .route("/assets/{hash}/worker.js", get(worker_js_versioned))
            .route("/v1/recognize", post(recognize_handler))
            .route("/v1/templates.bin", get(templates_bin))
            .route(
                "/v1/templates/{hash}/templates.bin",
                get(templates_bin_versioned),
            )
            .layer(compression)
            .with_state(state);

        let gz_html = app
            .clone()
            .oneshot(
                Request::get("/")
                    .header(header::ACCEPT_ENCODING, "gzip")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(gz_html.status(), StatusCode::OK);
        assert_eq!(gz_html.headers().get(header::CONTENT_ENCODING).unwrap(), "gzip");

        let gz_worker = app
            .clone()
            .oneshot(
                Request::get(format!("/assets/{}/worker.js", worker_hash()))
                    .header(header::ACCEPT_ENCODING, "gzip")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(gz_worker.status(), StatusCode::OK);
        assert_eq!(gz_worker.headers().get(header::CONTENT_ENCODING).unwrap(), "gzip");

        let no_gz_tpl = app
            .clone()
            .oneshot(
                Request::get("/v1/templates.bin")
                    .header(header::ACCEPT_ENCODING, "gzip")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(no_gz_tpl.status(), StatusCode::OK);
        assert!(no_gz_tpl.headers().get(header::CONTENT_ENCODING).is_none());

        let t_res = app
            .clone()
            .oneshot(Request::get("/v1/templates.bin").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(t_res.status(), StatusCode::OK);
        assert_eq!(
            t_res.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-cache"
        );
        assert_eq!(
            t_res.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );
        let t_etag = t_res
            .headers()
            .get(header::ETAG)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let t_hash = t_etag.trim_matches('"').to_owned();
        let t_bytes = t_res.into_body().collect().await.unwrap().to_bytes();
        assert!(t_bytes.starts_with(b"PIOV"));

        let t_304 = app
            .clone()
            .oneshot(
                Request::get("/v1/templates.bin")
                    .header(header::IF_NONE_MATCH, &t_etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(t_304.status(), StatusCode::NOT_MODIFIED);

        let t_ver_res = app
            .clone()
            .oneshot(
                Request::get(format!("/v1/templates/{t_hash}/templates.bin"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(t_ver_res.status(), StatusCode::OK);
        assert_eq!(
            t_ver_res.headers().get(header::CACHE_CONTROL).unwrap(),
            "public, max-age=31536000, immutable"
        );

        let t_ver_304 = app
            .clone()
            .oneshot(
                Request::get(format!("/v1/templates/{t_hash}/templates.bin"))
                    .header(header::IF_NONE_MATCH, &t_etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(t_ver_304.status(), StatusCode::NOT_MODIFIED);

        let t_stale = app
            .clone()
            .oneshot(
                Request::get("/v1/templates/stalehash/templates.bin")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(t_stale.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(
            t_stale.headers().get(header::LOCATION).unwrap(),
            &format!("/v1/templates/{t_hash}/templates.bin")
        );
        assert_eq!(
            t_stale.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );

        let boundary = "BOUNDARY_DETAILS";
        let png = piovision_core::image_io::encode_png_bytes(&canvas);
        let req = Request::post("/v1/recognize?details=1")
            .header("content-type", format!("multipart/form-data; boundary={boundary}"))
            .body(Body::from(multipart_body(boundary, "image", "deck.png", &png)))
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CACHE_CONTROL).unwrap(), "no-store");
        let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["characters"].as_array().unwrap().len(), 3);
        assert_eq!(body["cards"].as_array().unwrap().len(), 30);
        assert_eq!(body["character_details"].as_array().unwrap().len(), 3);
        assert_eq!(body["card_details"].as_array().unwrap().len(), 30);
        assert_eq!(
            body["character_details"][0]["image_url"],
            "https://example.test/api/image/raw/Face_0"
        );
        assert_eq!(body["character_details"][0]["english_name"], "EN Card 0");
        assert!(body["timing"]["total_ms"].as_f64().unwrap() > 0.0);
    }

    #[tokio::test]
    async fn assets_refresh_returns_detailed_diff_preserves_noop_and_supports_force() {
        use std::collections::HashMap;
        use std::sync::Mutex as StdMutex;

        #[derive(Clone)]
        struct UpstreamState {
            characters: Vec<Value>,
            actions: Vec<Value>,
            images: HashMap<String, Vec<u8>>,
        }

        let mk_img = |color: [u8; 3], pat: u8| -> Vec<u8> {
            piovision_core::image_io::encode_png_bytes(&make_synthetic_card(color, pat))
        };

        let mut images = HashMap::new();
        images.insert("Face_1".into(), mk_img([40, 80, 120], 1));
        images.insert("Face_2".into(), mk_img([90, 50, 140], 2));
        images.insert("Face_2_v2".into(), mk_img([200, 30, 60], 9));
        images.insert("Face_10".into(), mk_img([30, 170, 80], 3));
        images.insert("Face_11".into(), mk_img([180, 120, 40], 4));
        images.insert("Face_12".into(), mk_img([70, 180, 190], 5));

        let upstream_state = Arc::new(StdMutex::new(UpstreamState {
            characters: vec![
                json!({ "id": 1, "shareId": 1, "name": "角色一", "englishName": "Char One", "cardFace": "Face_1" }),
                json!({ "id": 2, "shareId": 2, "name": "角色二", "englishName": "Char Two", "cardFace": "Face_2" }),
            ],
            actions: vec![
                json!({ "id": 10, "shareId": 10, "name": "行动十", "englishName": "Action Ten", "cardFace": "Face_10" }),
                json!({ "id": 11, "shareId": 11, "name": "行动十一", "englishName": "Action Eleven", "cardFace": "Face_11" }),
            ],
            images,
        }));

        let mock_router = Router::new()
            .route(
                "/data/beta/CHS/characters",
                get({
                    let st = Arc::clone(&upstream_state);
                    move || async move {
                        let data = st.lock().unwrap().characters.clone();
                        Json(json!({ "success": true, "data": data }))
                    }
                }),
            )
            .route(
                "/data/beta/CHS/entities",
                get({
                    let st = Arc::clone(&upstream_state);
                    move || async move {
                        let data = st.lock().unwrap().actions.clone();
                        Json(json!({ "success": true, "data": data }))
                    }
                }),
            )
            .route(
                "/image/raw/{face}",
                get({
                    let st = Arc::clone(&upstream_state);
                    move |Path(face): Path<String>| async move {
                        let bytes = st
                            .lock()
                            .unwrap()
                            .images
                            .get(&face)
                            .cloned()
                            .expect("mock image exists");
                        ([(header::CONTENT_TYPE, "image/png")], bytes)
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move {
            axum::serve(listener, mock_router).await.unwrap();
        });

        let tmp = TempDir::new().unwrap();
        let app = create_app(ServerSettings {
            endpoint: Some(format!("http://{addr}")),
            cache_dir: Some(tmp.path().to_path_buf()),
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
        });

        // 1) Initial cold refresh
        let res1 = app
            .clone()
            .oneshot(Request::post("/v1/assets/refresh").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res1.status(), StatusCode::OK);
        let b1: Value =
            serde_json::from_slice(&res1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b1["ok"], true);
        assert_eq!(b1["forced"], false);
        assert_eq!(b1["changed"], true);
        assert_eq!(b1["initial_build"], true);
        assert!(b1.get("previous_templates_version").is_none());
        let ver1 = b1["templates_version"].as_str().unwrap().to_owned();
        assert!(b1["templates_bytes"].as_u64().unwrap() > 0);
        assert_eq!(b1["cards"], 4);
        assert_eq!(b1["previous_cards"], 0);
        assert_eq!(b1["characters"], 2);
        assert_eq!(b1["actions"], 2);
        assert_eq!(b1["downloaded"], 4);
        assert_eq!(b1["reused"], 0);
        assert_eq!(b1["added_count"], 4);
        assert_eq!(b1["removed_count"], 0);
        assert_eq!(b1["updated_count"], 0);
        assert!(b1["timing"]["total_ms"].as_f64().unwrap() >= 0.0);

        // 2) No-op incremental refresh preserves identical hash and skips download/build
        let res2 = app
            .clone()
            .oneshot(Request::post("/v1/assets/refresh").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res2.status(), StatusCode::OK);
        let b2: Value =
            serde_json::from_slice(&res2.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b2["forced"], false);
        assert_eq!(b2["changed"], false);
        assert_eq!(b2["initial_build"], false);
        assert_eq!(b2["previous_templates_version"], ver1);
        assert_eq!(b2["templates_version"], ver1);
        assert_eq!(b2["downloaded"], 0);
        assert_eq!(b2["reused"], 4);
        assert_eq!(b2["added_count"], 0);
        assert_eq!(b2["removed_count"], 0);
        assert_eq!(b2["updated_count"], 0);
        assert_eq!(b2["timing"]["download_ms"], 0.0);
        assert_eq!(b2["timing"]["build_ms"], 0.0);

        // 3) Mutate upstream: add 12, remove 10, face-update 2, metadata-update 11
        {
            let mut st = upstream_state.lock().unwrap();
            st.characters = vec![
                json!({ "id": 1, "shareId": 1, "name": "角色一", "englishName": "Char One", "cardFace": "Face_1" }),
                json!({ "id": 2, "shareId": 2, "name": "角色二", "englishName": "Char Two", "cardFace": "Face_2_v2" }),
            ];
            st.actions = vec![
                json!({ "id": 11, "shareId": 11, "name": "行动十一改", "englishName": "Action Eleven Revised", "cardFace": "Face_11" }),
                json!({ "id": 12, "shareId": 12, "name": "行动十二", "englishName": "Action Twelve", "cardFace": "Face_12" }),
            ];
        }

        let res3 = app
            .clone()
            .oneshot(Request::post("/v1/assets/refresh").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res3.status(), StatusCode::OK);
        let b3: Value =
            serde_json::from_slice(&res3.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b3["forced"], false);
        assert_eq!(b3["changed"], true);
        assert_eq!(b3["initial_build"], false);
        assert_eq!(b3["previous_templates_version"], ver1);
        let ver3 = b3["templates_version"].as_str().unwrap().to_owned();
        assert_ne!(ver3, ver1);
        assert_eq!(b3["cards"], 4);
        assert_eq!(b3["previous_cards"], 4);
        assert_eq!(b3["downloaded"], 2);
        assert_eq!(b3["reused"], 2);
        assert_eq!(b3["added_count"], 1);
        assert_eq!(b3["removed_count"], 1);
        assert_eq!(b3["updated_count"], 2);
        assert_eq!(b3["face_updated_count"], 1);
        assert_eq!(b3["metadata_updated_count"], 1);
        assert_eq!(b3["added"][0]["id"], 12);
        assert_eq!(b3["removed"][0]["id"], 10);
        let updated = b3["updated"].as_array().unwrap();
        let u_face = updated.iter().find(|u| u["id"] == 2).unwrap();
        assert_eq!(u_face["face_changed"], true);
        assert_eq!(u_face["metadata_changed"], false);
        assert_eq!(u_face["previous_card_face"], "Face_2");
        let u_meta = updated.iter().find(|u| u["id"] == 11).unwrap();
        assert_eq!(u_meta["face_changed"], false);
        assert_eq!(u_meta["metadata_changed"], true);
        assert_eq!(u_meta["previous_name"], "行动十一");
        assert_eq!(u_meta["previous_english_name"], "Action Eleven");

        // 4) Forced rebuild re-downloads all 4 templates while keeping previous version/cards accurate
        let res4 = app
            .clone()
            .oneshot(
                Request::post("/v1/assets/refresh?force=1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res4.status(), StatusCode::OK);
        let b4: Value =
            serde_json::from_slice(&res4.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b4["forced"], true);
        assert_eq!(b4["changed"], true);
        assert_eq!(b4["initial_build"], false);
        assert_eq!(b4["previous_templates_version"], ver3);
        let ver4 = b4["templates_version"].as_str().unwrap().to_owned();
        assert_eq!(b4["downloaded"], 4);
        assert_eq!(b4["reused"], 0);
        assert_eq!(b4["added_count"], 0);
        assert_eq!(b4["removed_count"], 0);
        assert_eq!(b4["updated_count"], 0);

        // 5) GET /v1/assets includes active templates_bytes and matching version
        let info_res = app
            .oneshot(Request::get("/v1/assets").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(info_res.status(), StatusCode::OK);
        let info_body: Value =
            serde_json::from_slice(&info_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(info_body["templates_version"], ver4);
        assert_eq!(info_body["templates_bytes"], b4["templates_bytes"]);

        mock_task.abort();
    }
}
