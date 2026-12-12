FROM rust:1.100.1-slim-trixie AS builder

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates binaryen \
    && rm -rf /var/lib/apt/lists/* \
    && arch="$(uname -m)" \
    && curl -fsSL "https://github.com/wasm-bindgen/wasm-pack/releases/download/v0.15.1/wasm-pack-v0.15.1-${arch}-unknown-linux-musl.tar.gz" \
       | tar -xz -C /usr/local/bin --strip-components=1 "wasm-pack-v0.15.1-${arch}-unknown-linux-musl/wasm-pack" \
    && rustup target add wasm32-unknown-unknown

# Pre-build workspace dependencies in cached Docker layers before copying sources.
COPY Cargo.toml Cargo.lock* ./
COPY crates/piovision-core/Cargo.toml crates/piovision-core/Cargo.toml
COPY crates/piovision-wasm/Cargo.toml crates/piovision-wasm/Cargo.toml
COPY crates/piovision/Cargo.toml crates/piovision/Cargo.toml

RUN mkdir -p crates/piovision-core/src crates/piovision-wasm/src crates/piovision/src \
    && printf 'pub fn _stub() {}\n' > crates/piovision-core/src/lib.rs \
    && printf 'pub fn _stub() {}\n' > crates/piovision-wasm/src/lib.rs \
    && printf 'fn main() {}\n' > crates/piovision/src/main.rs \
    && RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown -p piovision-wasm \
    && cargo build --release --bin piovision

COPY data ./data
COPY crates ./crates

RUN touch crates/piovision-core/src/lib.rs crates/piovision-wasm/src/lib.rs crates/piovision/src/main.rs crates/piovision/build.rs \
    && RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/piovision-wasm --release --target web --out-dir ../piovision/web/pkg \
    && cargo build --release --bin piovision \
    && strip /app/target/release/piovision

FROM debian:trixie-slim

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
