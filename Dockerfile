FROM rust:1.100-slim AS builder

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && arch="$(uname -m)" \
    && curl -fsSL "https://github.com/wasm-bindgen/wasm-pack/releases/download/v0.15.1/wasm-pack-v0.15.1-${arch}-unknown-linux-musl.tar.gz" \
       | tar -xz -C /usr/local/bin --strip-components=1 "wasm-pack-v0.15.1-${arch}-unknown-linux-musl/wasm-pack" \
    && rustup target add wasm32-unknown-unknown

COPY Cargo.toml Cargo.lock* ./
COPY data ./data
COPY crates ./crates

RUN RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/piovision-wasm --release --target web --out-dir ../piovision/web/pkg \
    && cargo build --release --bin piovision

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /usr/sbin/nologin piovision \
    && mkdir -p /var/cache/piovision \
    && chown -R piovision:piovision /var/cache/piovision

ENV PIOVISION_CACHE_DIR=/var/cache/piovision \
    MIMALLOC_PURGE_DELAY=10

COPY --from=builder /app/target/release/piovision /usr/local/bin/piovision

USER piovision
EXPOSE 8000

CMD ["piovision", "serve", "--host", "0.0.0.0"]
