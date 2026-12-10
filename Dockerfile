FROM rust:1.100-slim AS builder

WORKDIR /app
COPY Cargo.toml Cargo.lock* ./
COPY data ./data
COPY crates ./crates

RUN cargo build --release --bin piovision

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
