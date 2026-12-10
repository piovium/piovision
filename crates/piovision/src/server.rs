use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use arc_swap::ArcSwap;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use piovision_core::error::DeckVisionError;
use piovision_core::index::{CardAsset, TemplateIndex};
use piovision_core::recognize::{RecognitionTiming, recognize_image_bytes};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha1::{Digest, Sha1};
use tokio::sync::Mutex;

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
    let digest = Sha1::digest(bytes);
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    hex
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

use crate::assets::{AssetInfo, AssetStore};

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

#[derive(Clone)]
pub struct AppState {
    pub settings: ServerSettings,
    pub index: Arc<ArcSwap<Option<Arc<TemplateIndex>>>>,
    pub templates_hash: Arc<ArcSwap<Option<String>>>,
    pub asset_lock: Arc<Mutex<()>>,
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
}

#[derive(Serialize)]
struct AssetsInfoResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    templates_version: Option<String>,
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
    let (initial_index, initial_hash) = {
        let store = settings.store();
        match store.load_cached_template_index_sync() {
            Ok(idx) => {
                let hash = compute_templates_hash_sync(&store.templates_path, &idx);
                (Some(Arc::new(idx)), hash)
            }
            Err(_) => (None, None),
        }
    };

    let state = AppState {
        settings: settings.clone(),
        index: Arc::new(ArcSwap::from_pointee(initial_index)),
        templates_hash: Arc::new(ArcSwap::from_pointee(initial_hash)),
        asset_lock: Arc::new(Mutex::new(())),
    };

    if warmup_if_missing && state.index.load().is_none() {
        spawn_background_warmup(state.clone());
    }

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
        .with_state(state)
}

fn spawn_background_warmup(state: AppState) {
    tokio::spawn(async move {
        if let Err(err) = ensure_index_loaded(&state).await {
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

fn compute_templates_hash_sync(templates_path: &std::path::Path, index: &TemplateIndex) -> Option<String> {
    if templates_path.exists()
        && let Ok(disk) = std::fs::read(templates_path)
    {
        return Some(compute_hash(&disk));
    }
    index.to_bytes().ok().map(|b| compute_hash(&b))
}

async fn resolve_templates_hash(state: &AppState) -> Option<String> {
    if let Some(hash) = state.templates_hash.load().as_ref() {
        return Some(hash.clone());
    }
    let idx = state.index.load().as_ref().as_ref().map(Arc::clone)?;
    let templates_path = state.settings.store().templates_path;
    let hash = tokio::task::spawn_blocking(move || compute_templates_hash_sync(&templates_path, &idx))
        .await
        .ok()
        .flatten()?;
    state.templates_hash.store(Arc::new(Some(hash.clone())));
    Some(hash)
}

async fn load_templates_bytes(
    state: &AppState,
    index: Arc<TemplateIndex>,
) -> Result<Vec<u8>, DeckVisionError> {
    let templates_path = state.settings.store().templates_path;
    match tokio::task::spawn_blocking(move || {
        if templates_path.exists()
            && let Ok(disk) = std::fs::read(&templates_path)
        {
            return Ok(disk);
        }
        index.to_bytes()
    })
    .await
    {
        Ok(res) => res,
        Err(e) => Err(DeckVisionError::with_details(
            "internal_server_error",
            "Failed to load template binary.",
            json!({ "cause": e.to_string() }),
        )),
    }
}

async fn templates_bin(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let index = match ensure_index_loaded(&state).await {
        Ok(idx) => idx,
        Err(err) => return error_response(err),
    };

    if let Some(cur) = resolve_templates_hash(&state).await {
        let etag = format_etag(&cur);
        if if_none_match_hits(&headers, &etag) {
            return not_modified_response(&etag, REVALIDATE_CACHE_CONTROL);
        }
    }

    let bytes = match load_templates_bytes(&state, index).await {
        Ok(b) => b,
        Err(err) => return error_response(err),
    };

    let hash = compute_hash(&bytes);
    let etag = format_etag(&hash);
    state.templates_hash.store(Arc::new(Some(hash)));

    serve_cached_asset(
        &headers,
        "application/octet-stream",
        REVALIDATE_CACHE_CONTROL,
        &etag,
        bytes,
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
    let index = match ensure_index_loaded(&state).await {
        Ok(idx) => idx,
        Err(err) => return error_response(err),
    };

    if let Some(cur) = resolve_templates_hash(&state).await {
        if hash != cur {
            return templates_redirect_response(&cur);
        }
        let etag = format_etag(&cur);
        if if_none_match_hits(&headers, &etag) {
            return not_modified_response(&etag, IMMUTABLE_CACHE_CONTROL);
        }
    }

    let bytes = match load_templates_bytes(&state, index).await {
        Ok(b) => b,
        Err(err) => return error_response(err),
    };

    let actual_hash = compute_hash(&bytes);
    state
        .templates_hash
        .store(Arc::new(Some(actual_hash.clone())));

    if hash != actual_hash {
        return templates_redirect_response(&actual_hash);
    }

    let etag = format_etag(&actual_hash);
    serve_cached_asset(
        &headers,
        "application/octet-stream",
        IMMUTABLE_CACHE_CONTROL,
        &etag,
        bytes,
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
    let info = store.info();
    if store.is_ready() {
        let templates_version = resolve_templates_hash(&state).await;
        no_store_json(
            StatusCode::OK,
            &ReadyResponse {
                ok: true,
                templates_version,
                info,
            },
        )
    } else {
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
}

async fn assets_info(State(state): State<AppState>) -> Response {
    let info = state.settings.store().info();
    let templates_version = resolve_templates_hash(&state).await;
    no_store_json(
        StatusCode::OK,
        &AssetsInfoResponse {
            templates_version,
            info,
        },
    )
}

async fn assets_refresh(State(state): State<AppState>) -> Response {
    let _guard = state.asset_lock.lock().await;
    let store = state.settings.store();
    let templates_path = store.templates_path.clone();
    match store.refresh().await {
        Ok((cards, idx)) => {
            let idx = Arc::new(idx);
            let idx_for_hash = Arc::clone(&idx);
            let templates_version = tokio::task::spawn_blocking(move || {
                compute_templates_hash_sync(&templates_path, &idx_for_hash)
            })
            .await
            .ok()
            .flatten();
            state.index.store(Arc::new(Some(idx)));
            state
                .templates_hash
                .store(Arc::new(templates_version.clone()));
            let info = store.info();
            no_store_json(
                StatusCode::OK,
                &RefreshResponse {
                    ok: true,
                    cards: cards.len(),
                    templates_version,
                    info,
                },
            )
        }
        Err(err) => error_response(err),
    }
}

async fn ensure_index_loaded(state: &AppState) -> Result<Arc<TemplateIndex>, DeckVisionError> {
    if let Some(idx) = state.index.load().as_ref() {
        return Ok(Arc::clone(idx));
    }
    let _guard = state.asset_lock.lock().await;
    if let Some(idx) = state.index.load().as_ref() {
        return Ok(Arc::clone(idx));
    }
    let store = state.settings.store();
    let templates_path = store.templates_path.clone();
    let idx = Arc::new(store.load_or_refresh_template_index().await?);
    let idx_for_hash = Arc::clone(&idx);
    let hash = tokio::task::spawn_blocking(move || {
        compute_templates_hash_sync(&templates_path, &idx_for_hash)
    })
    .await
    .ok()
    .flatten();
    state.index.store(Arc::new(Some(Arc::clone(&idx))));
    state.templates_hash.store(Arc::new(hash));
    Ok(idx)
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

    let index = match ensure_index_loaded(&state).await {
        Ok(idx) => idx,
        Err(err) => return error_response(err),
    };

    let index_for_run = Arc::clone(&index);
    let result = tokio::task::spawn_blocking(move || recognize_image_bytes(&bytes, &index_for_run)).await;
    match result {
        Ok(Ok((output, timing))) => {
            if query.wants_details() {
                let endpoint = state.settings.store().endpoint;
                let by_id: HashMap<i64, &CardAsset> =
                    index.cards.iter().map(|c| (c.id, c)).collect();
                let to_detail = |id: i64| -> CardDetail {
                    if let Some(card) = by_id.get(&id) {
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
            index: Arc::new(ArcSwap::from_pointee(Some(index))),
            templates_hash: Arc::new(ArcSwap::from_pointee(None)),
            asset_lock: Arc::new(Mutex::new(())),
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
            index: Arc::new(ArcSwap::from_pointee(Some(index))),
            templates_hash: Arc::new(ArcSwap::from_pointee(None)),
            asset_lock: Arc::new(Mutex::new(())),
        };
        let app = Router::new()
            .route("/v1/recognize", post(recognize_handler))
            .route("/v1/templates.bin", get(templates_bin))
            .route(
                "/v1/templates/{hash}/templates.bin",
                get(templates_bin_versioned),
            )
            .with_state(state);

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
}
