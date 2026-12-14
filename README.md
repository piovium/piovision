# piovision

Ultra-fast pure-Rust reimplementation of `deck-vision` for Genius Invokation TCG (GI-TCG) deck image recognition, share-code generation, and HTTP serving.

## Architecture & Performance Optimizations

`piovision` combines a native Rust + SIMD tech stack with a two-stage algorithmic overhaul to achieve **100x–500x+** speedup over the original Python/OpenCV/NumPy baseline, and ships a browser-side **WebAssembly SIMD128 (`piovision-wasm`) Web Worker** UI so image recognition can run **100% locally in the browser** with zero image uploads:

1. **Compact Binary Index (`templates.bin`, ~1.3 MB)**
   - v4 binary format storing card metadata JSON and an MCU-aligned (`48×64` per tile, edge-clamped) JPEG Q92 `35×60` sprite atlas (~1.3 MB for 642 cards, down from ~5.0 MB), omitting redundant `coarse_inner` and `fine_inner_gray` arrays on disk/wire and deriving them in-memory on load.
   - Streaming `assets refresh` supports incremental reuse of unchanged `(id, card_face)` templates (`--force` or `?force=1` for full rebuild) without retaining full-resolution images in memory or on disk.
   - Configured with `mimalloc` (`MIMALLOC_PURGE_DELAY=10`) and bounded `tokio`/`rayon` container thread pools for minimal steady-state RSS.
2. **Two-Stage Coarse-to-Fine SIMD Matching**
   - **Stage 1 (Coarse Filter)**: `8×14×3` (336-dim) zero-mean L2-normalized inner-card descriptor (~840 KB total for 642 cards, resident in CPU L2 cache) scanned with 8-wide unrolled FMA dot products to select Top-16 candidates.
   - **Stage 2 (Fine Verification)**: Single-pass weighted `u8` L1 SAD (`35×60` inner RGB, full RGB, and precomputed BT.601 inner grayscale) + coarse ZNCC evaluated only on the Top-16 candidates, with dynamic early-exit on crop variants (`score >= 0.86 && margin >= 0.05`) and GI-TCG deck legality repair.
   - Matching all detected candidates takes **0.7–2.1 ms** per image across 642 cards.
3. **Adaptive Pixel-Budget Detection & Scanline RLE Connected Components**
   - Caps detection resolution at ~520K pixels using `fast_image_resize` while preserving full resolution on compact screenshots (`408×696`) with zero-copy borrowing.
   - Replaces 18 Canny + contour passes with a single-pass parallel multi-cue mask extractor (`non_white`, `bg_luma_diff` immune to JPEG 4:2:0 chroma subsampling, division-free `sat_mask`, and Sobel edges) + two-pointer Scanline RLE Connected Components with compact root remapping.
   - Grid completion automatically interpolates internal missing rows/columns before outward extension.
4. **Fast Image I/O, Browser-Native WASM Decode & HTTP Compression**
   - Native engine uses `zune-jpeg` (SIMD IDCT + EXIF orientation handling) for JPEGs and `image` (`into_rgb8`) for PNG/WebP/BMP with decompression-bomb dimension/pixel limits (`16384×16384`, `40M` pixels), zero-temp-file in-memory HTTP upload handling, and a pre-compiled `AhoCorasick` automaton for `data/block_words.txt`.
   - Browser Worker (`piovision-wasm`, ~1.28 MB raw / ~514 KB gzip via `wasm-opt -O3 --enable-simd`) preloads WASM in parallel with `/readyz` and uses browser-native `createImageBitmap` + `OffscreenCanvas` for both JPEG/PNG/WebP/AVIF decoding and template atlas unpacking.
   - Server enables `tower-http` Brotli/Gzip compression on HTML, JS, WASM, SVG, and JSON responses while serving pre-compressed `templates.bin` directly from memory via atomic `ArcSwap` snapshots.

## Measured Benchmark (642 Cards, Release Build, 10-Run Average)

| Image | Dimensions | Avg Total | Min Total | Decode | Detect | Match | Grid | Fallback | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `deck_img_3.jpg` | `408×696` | 4.60 ms | 4.47 ms | 0.85 ms | 2.79 ms | 0.75 ms | 0.20 ms | `false` | `MATCH` |
| `deck_img_5.png` | `1014×517` | 6.67 ms | 6.52 ms | 1.75 ms | 3.80 ms | 1.09 ms | 0.01 ms | `false` | `MATCH` |
| `deck_img_7.jpg` | `1200×1630` | 12.45 ms | 12.23 ms | 4.07 ms | 7.11 ms | 1.23 ms | 0.02 ms | `false` | `MATCH` |
| `deck_img_6.jpg` | `1220×2712` | 19.76 ms | 19.01 ms | 11.28 ms | 7.02 ms | 1.43 ms | 0.02 ms | `false` | `MATCH` |
| `deck_img_1.png` | `1084×1472` | 20.86 ms | 19.81 ms | 11.13 ms | 7.60 ms | 2.08 ms | 0.02 ms | `false` | `MATCH` |
| `deck_img_2.png` | `1200×1630` | 22.35 ms | 21.78 ms | 13.03 ms | 7.32 ms | 1.96 ms | 0.02 ms | `false` | `MATCH` |
| `deck_img_4.jpg` | `1080×3387` | 28.16 ms | 27.19 ms | 19.28 ms | 7.47 ms | 1.38 ms | 0.02 ms | `false` | `MATCH` |

## Setup with `mise`

Toolchain is pinned in `mise.toml` (`rust = "1.100.1"`, `wasm-pack = "0.15.1"`):

```sh
mise trust
mise exec -- rustup target add wasm32-unknown-unknown
mise run build      # builds SIMD128 WASM bundle + native binary embedding it
mise run test
```

## CLI Usage

```sh
# Download card metadata & faces concurrently and build templates.bin
mise exec -- cargo run --release -- assets refresh

# Inspect cache status
mise exec -- cargo run --release -- assets info

# Recognize an image (share code only, or --json + --timing)
mise exec -- cargo run --release -- recognize examples/deck_img_5.png --json --timing

# Benchmark across example images
mise run bench

# Start HTTP server
mise run serve
```

## HTTP API & Apple HIG WASM Web UI

- `GET /` — built-in single-file Apple HIG web interface (drag-and-drop, `⌘V`/`Ctrl+V` paste, Light/Dark mode, bilingual 中文/EN with official card names, grouped/all-30 card views, and per-stage latency bars), served with strong `ETag` (`304 Not Modified`), `Vary: Accept-Encoding`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-cache`.
- `GET /assets/{hash}/worker.js`, `GET /assets/{hash}/piovision_wasm.js`, `GET /assets/{hash}/piovision_wasm_bg.wasm` — content-hashed browser Web Worker and SIMD128 WASM module running recognition locally in the client (`Cache-Control: public, max-age=31536000, immutable`). Unversioned paths (`/worker.js`, `/pkg/piovision_wasm.js`, `/pkg/piovision_wasm_bg.wasm`) remain available with `Cache-Control: no-cache` + `ETag`. Falls back transparently to `POST /v1/recognize?details=1` if WASM is unavailable.
- `GET /v1/templates/{hash}/templates.bin` & `GET /v1/templates.bin` — compact v4 template index (~1.3 MB JPEG Q92 atlas). Versioned requests matching the active index hash are served with `Cache-Control: public, max-age=31536000, immutable` (stale hashes receive a `307 Temporary Redirect` with `Cache-Control: no-store`); unversioned requests use `Cache-Control: no-cache` + strong `ETag`.
- `GET /assets/{hash}/favicon.svg` & `GET /favicon.svg` — SVG app icon (`public, max-age=31536000, immutable` when matching the current hash; `no-cache` + `ETag` otherwise).
- `GET /healthz` — process health check (`{"ok": true}`, `Cache-Control: no-store`).
- `GET /readyz` — `200` with `templates_version` when metadata and `templates.bin` are cached, `503` (`asset_cache_not_ready`) otherwise (`Cache-Control: no-store`).
- `GET /v1/assets` — asset cache status, active `templates_version`, and `templates_bytes` (`Cache-Control: no-store`).
- `POST /v1/assets/refresh` — concurrently refreshes metadata/images (reusing unchanged templates and skipping JPEG re-encoding on no-op refreshes; pass `?force=1` for a full rebuild), atomically swaps the in-memory snapshot, and returns detailed version/size info, per-stage `timing`, and bounded card diffs (`added`, `removed`, `updated`) (`no-store`).
- `POST /v1/recognize` — accepts `multipart/form-data` field `image` in memory (no temp files) and runs recognition on `tokio::task::spawn_blocking` guarded by a concurrency semaphore (`no-store`). Pass `?details=1` to include `character_details`, `card_details`, and `timing`.

Environment variables:

- `HOST` / `PORT` (defaults: `127.0.0.1` / `8000`)
- `ASSETS_API_ENDPOINT` (default: `https://static-data.piovium.org/api/v5`)
- `PIOVISION_CACHE_DIR` / `DECK_VISION_CACHE_DIR`
- `DECK_VISION_MAX_UPLOAD_BYTES` (default: `20971520`)

## CDN & Caching Behavior

- `GET /` and unversioned asset paths (`/worker.js`, `/pkg/piovision_wasm.js`, `/pkg/piovision_wasm_bg.wasm`, `/favicon.svg`, `/v1/templates.bin`) emit `Cache-Control: no-cache`, strong `ETag` (`304 Not Modified` on `If-None-Match`), `Vary: Accept-Encoding`, and `X-Content-Type-Options: nosniff` so deployments and index updates take effect immediately.
- Content-hashed asset paths (`/assets/{hash}/worker.js`, `/assets/{hash}/piovision_wasm.js`, `/assets/{hash}/piovision_wasm_bg.wasm`, `/assets/{hash}/favicon.svg`, `/v1/templates/{hash}/templates.bin`) emit `Cache-Control: public, max-age=31536000, immutable` for zero-origin-hit CDN caching and instant invalidation on deploy or asset refresh.
- `/healthz`, `/readyz`, `/v1/assets`, `/v1/assets/refresh`, `/v1/recognize`, stale `404` / `307` responses, and error responses send `Cache-Control: no-store`.
- On cold startup with an empty cache, `serve` warms the card index asynchronously in the background while `/healthz` returns `200` immediately.

## Docker & Railway Deployment

```sh
docker build -t piovision .
docker run --rm -p 8000:8000 -v piovision-cache:/var/cache/piovision piovision
```

For **Railway**:
- **Builder**: Uses the root `Dockerfile` with `rust:1.100.1-slim-trixie` -> `debian:trixie-slim` and pure Docker layer dependency caching (no service-scoped BuildKit cache mount IDs required) plus graceful `SIGTERM` shutdown.
- **Healthcheck path**: `/healthz` (returns `200` immediately while `/readyz` warms the card index in the background).
- **Port**: Reads Railway's injected `PORT` environment variable automatically.
- **Persistent Volume (optional)**: Mount at `/var/cache/piovision` to persist `cards.json` and `templates.bin` across deploys (the container runs as `root` by default for out-of-the-box volume write compatibility).
