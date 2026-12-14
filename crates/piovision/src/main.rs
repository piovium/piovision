mod assets;
mod server;

use std::path::PathBuf;
use std::process::ExitCode;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::{Parser, Subcommand};
use piovision_core::error::DeckVisionError;
use piovision_core::recognize::recognize_image_bytes;
use serde_json::json;

use crate::assets::AssetStore;
use crate::server::{ServerSettings, create_app_for_server, read_max_upload_bytes};

#[derive(Parser)]
#[command(name = "piovision", version, about = "Ultra-fast Genius Invokation TCG deck recognition")]
struct Cli {
    #[arg(long, global = true, env = "ASSETS_API_ENDPOINT")]
    endpoint: Option<String>,

    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Recognize {
        image: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        timing: bool,
    },
    Assets {
        #[command(subcommand)]
        action: AssetsAction,
    },
    Serve {
        #[arg(long, env = "HOST", default_value = "127.0.0.1")]
        host: String,
        #[arg(long, env = "PORT", default_value_t = 8000)]
        port: u16,
    },
    Bench {
        images: Vec<PathBuf>,
        #[arg(long, default_value_t = 10)]
        runs: usize,
    },
}

#[derive(Subcommand)]
enum AssetsAction {
    Refresh {
        #[arg(long)]
        force: bool,
    },
    Info,
}

fn print_error_and_exit(err: &DeckVisionError) -> ExitCode {
    eprintln!(
        "{}",
        serde_json::to_string(err).unwrap_or_else(|_| format!(r#"{{"error":"{}"}}"#, err.error))
    );
    ExitCode::from(2)
}

fn read_thread_limit(env_key: &str, max_default: usize) -> usize {
    if let Ok(raw) = std::env::var(env_key)
        && let Ok(val) = raw.trim().parse::<usize>()
        && val > 0
    {
        return val;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    cpus.clamp(1, max_default)
}

fn main() -> ExitCode {
    let rayon_threads = read_thread_limit("RAYON_NUM_THREADS", 4);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon_threads)
        .build_global();

    let tokio_threads = read_thread_limit("TOKIO_WORKER_THREADS", 2);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(tokio_threads)
        .max_blocking_threads(8)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("failed to build async runtime: {err}");
            return ExitCode::from(2);
        }
    };

    runtime.block_on(async_main())
}

async fn async_main() -> ExitCode {
    let cli = Cli::parse();
    let cache_dir = cli.cache_dir.as_deref();
    let endpoint = cli.endpoint.as_deref();

    match cli.command {
        Commands::Assets { action } => {
            let store = AssetStore::new(endpoint, cache_dir);
            match action {
                AssetsAction::Refresh { force } => match store.refresh(force).await {
                    Ok(outcome) => {
                        let info = store.info();
                        let payload = json!({
                            "ok": true,
                            "cards": outcome.cards.len(),
                            "templates_version": outcome.templates_version,
                            "endpoint": info.endpoint,
                            "cache_dir": info.cache_dir,
                            "metadata_cached": info.metadata_cached,
                            "templates_cached": info.templates_cached,
                            "images_cached": info.images_cached,
                            "characters": info.characters,
                            "actions": info.actions,
                            "forced": outcome.report.forced,
                            "changed": outcome.report.changed,
                            "initial_build": outcome.report.initial_build,
                            "previous_templates_version": outcome.report.previous_templates_version,
                            "templates_bytes": outcome.report.templates_bytes,
                            "previous_cards": outcome.report.previous_cards,
                            "previous_characters": outcome.report.previous_characters,
                            "previous_actions": outcome.report.previous_actions,
                            "downloaded": outcome.report.downloaded,
                            "reused": outcome.report.reused,
                            "added_count": outcome.report.added_count,
                            "removed_count": outcome.report.removed_count,
                            "updated_count": outcome.report.updated_count,
                            "face_updated_count": outcome.report.face_updated_count,
                            "metadata_updated_count": outcome.report.metadata_updated_count,
                            "diff_truncated": outcome.report.diff_truncated,
                            "added": outcome.report.added,
                            "removed": outcome.report.removed,
                            "updated": outcome.report.updated,
                            "timing": outcome.report.timing,
                        });
                        println!("{payload}");
                        ExitCode::SUCCESS
                    }
                    Err(err) => print_error_and_exit(&err),
                },
                AssetsAction::Info => {
                    println!(
                        "{}",
                        serde_json::to_string(&store.info()).expect("json serialization succeeds")
                    );
                    ExitCode::SUCCESS
                }
            }
        }
        Commands::Recognize {
            image,
            json: as_json,
            timing,
        } => {
            if !image.exists() {
                return print_error_and_exit(&DeckVisionError::with_details(
                    "image_not_found",
                    "Input image does not exist.",
                    json!({ "path": image.to_string_lossy() }),
                ));
            }
            let bytes = match std::fs::read(&image) {
                Ok(b) => b,
                Err(e) => {
                    return print_error_and_exit(&DeckVisionError::with_details(
                        "image_read_failed",
                        "Input image could not be read as an image.",
                        json!({ "path": image.to_string_lossy(), "cause": e.to_string() }),
                    ));
                }
            };
            let store = AssetStore::new(endpoint, cache_dir);
            let index = match store.load_or_refresh_template_index().await {
                Ok(idx) => idx,
                Err(err) => return print_error_and_exit(&err),
            };
            match recognize_image_bytes(&bytes, &index) {
                Ok((output, t)) => {
                    if timing {
                        eprintln!(
                            "timing: total={:.2}ms decode={:.2}ms detect={:.2}ms match={:.2}ms grid={:.2}ms select={:.2}ms share_code={:.2}ms fallback={} candidates={}",
                            t.total_ms,
                            t.decode_ms,
                            t.detect_ms,
                            t.match_ms,
                            t.grid_ms,
                            t.select_ms,
                            t.share_code_ms,
                            t.used_fallback,
                            t.candidates_detected
                        );
                    }
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string(&output).expect("json serialization succeeds")
                        );
                    } else {
                        println!("{}", output.code);
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => print_error_and_exit(&err),
            }
        }
        Commands::Serve { host, port } => {
            let settings = ServerSettings {
                endpoint: endpoint.map(str::to_owned),
                cache_dir: cache_dir.map(PathBuf::from),
                max_upload_bytes: read_max_upload_bytes(),
            };
            let app = create_app_for_server(settings);
            let addr = format!("{host}:{port}");
            let listener = match tokio::net::TcpListener::bind(&addr).await {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("failed to bind {addr}: {e}");
                    return ExitCode::from(2);
                }
            };
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await
            {
                eprintln!("server error: {e}");
                return ExitCode::from(2);
            }
            ExitCode::SUCCESS
        }
        Commands::Bench { images, runs } => {
            if images.is_empty() {
                eprintln!("Usage: piovision bench <IMAGES...> [--runs N]");
                return ExitCode::from(2);
            }
            let store = AssetStore::new(endpoint, cache_dir);
            let t_load = std::time::Instant::now();
            let index = match store.load_or_refresh_template_index().await {
                Ok(idx) => idx,
                Err(err) => return print_error_and_exit(&err),
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            println!("Index loaded: {} cards in {:.2} ms", index.cards.len(), load_ms);

            let mut all_ok = true;
            for path in images {
                let bytes = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("read failed {}: {e}", path.display());
                        all_ok = false;
                        continue;
                    }
                };
                // Warmup 1 run
                let warmup = recognize_image_bytes(&bytes, &index);
                if let Err(err) = warmup {
                    println!(
                        "{}: FAILED ({}: {})",
                        path.display(),
                        err.error,
                        err.message
                    );
                    all_ok = false;
                    continue;
                }

                let mut totals = Vec::with_capacity(runs);
                let mut decodes = Vec::with_capacity(runs);
                let mut detects = Vec::with_capacity(runs);
                let mut matches = Vec::with_capacity(runs);
                let mut grids = Vec::with_capacity(runs);
                let mut last_code = String::new();
                let mut fallback = false;

                for _ in 0..runs.max(1) {
                    match recognize_image_bytes(&bytes, &index) {
                        Ok((out, t)) => {
                            last_code = out.code;
                            fallback = t.used_fallback;
                            totals.push(t.total_ms);
                            decodes.push(t.decode_ms);
                            detects.push(t.detect_ms);
                            matches.push(t.match_ms);
                            grids.push(t.grid_ms);
                        }
                        Err(err) => {
                            eprintln!("{}: error {}", path.display(), err);
                            all_ok = false;
                        }
                    }
                }

                let avg = |v: &[f64]| v.iter().sum::<f64>() / (v.len().max(1) as f64);
                let min_t = totals.iter().copied().fold(f64::INFINITY, f64::min);
                let expected_path = path.with_file_name(format!(
                    "{}_code.txt",
                    path.file_stem().unwrap_or_default().to_string_lossy()
                ));
                let match_status = if expected_path.exists() {
                    let expected = std::fs::read_to_string(&expected_path)
                        .unwrap_or_default()
                        .trim()
                        .to_owned();
                    if expected == last_code {
                        "MATCH".to_owned()
                    } else {
                        all_ok = false;
                        format!("MISMATCH(expected={expected}, got={last_code})")
                    }
                } else {
                    last_code.clone()
                };

                println!(
                    "{:<28} | avg={:>6.2}ms min={:>6.2}ms (dec={:>5.2} det={:>5.2} mat={:>5.2} grd={:>5.2}) fb={:<5} | {}",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    avg(&totals),
                    min_t,
                    avg(&decodes),
                    avg(&detects),
                    avg(&matches),
                    avg(&grids),
                    fallback,
                    match_status
                );
            }

            if all_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
