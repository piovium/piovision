import init, { WasmEngine } from "/assets/__WASM_JS_HASH__/piovision_wasm.js";

let engine = null;
let wasmInitPromise = null;

function ensureWasmInit() {
  if (!wasmInitPromise) {
    if (typeof createImageBitmap !== "function" || typeof OffscreenCanvas === "undefined") {
      wasmInitPromise = Promise.reject(new Error("offscreen_canvas_unsupported"));
    } else {
      wasmInitPromise = init({
        module_or_path: "/assets/__WASM_BG_HASH__/piovision_wasm_bg.wasm",
      });
    }
  }
  return wasmInitPromise;
}

async function decodeToRgba(blob, options) {
  const bitmap = options ? await createImageBitmap(blob, options) : await createImageBitmap(blob);
  const w = bitmap.width;
  const h = bitmap.height;
  try {
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("canvas_2d_unavailable");
    }
    ctx.drawImage(bitmap, 0, 0);
    const imgData = ctx.getImageData(0, 0, w, h);
    const rgba = new Uint8Array(
      imgData.data.buffer,
      imgData.data.byteOffset,
      imgData.data.byteLength,
    );
    return { width: w, height: h, rgba };
  } finally {
    bitmap.close();
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === "preload") {
    ensureWasmInit().catch(() => {});
    return;
  }

  if (msg.type === "load_templates" || msg.type === "init") {
    try {
      const templatesUrl = msg.templatesVersion
        ? `/v1/templates/${encodeURIComponent(msg.templatesVersion)}/templates.bin`
        : "/v1/templates.bin";
      const [, templatesRes] = await Promise.all([
        ensureWasmInit(),
        fetch(templatesUrl),
      ]);
      if (!templatesRes.ok) {
        throw new Error(`templates_fetch_failed:${templatesRes.status}`);
      }
      const buf = await templatesRes.arrayBuffer();
      const bytes = new Uint8Array(buf);
      if (
        bytes.byteLength < 24 ||
        bytes[0] !== 0x50 ||
        bytes[1] !== 0x49 ||
        bytes[2] !== 0x4f ||
        bytes[3] !== 0x56
      ) {
        throw new Error("templates_magic_mismatch");
      }
      const view = new DataView(buf);
      const version = view.getUint32(4, true);
      if (version !== 4) {
        throw new Error(`templates_version_mismatch:${version}`);
      }
      const cardCount = view.getUint32(8, true);
      const metaLen = view.getUint32(12, true);
      const cols = view.getUint32(16, true);
      const jpegLen = view.getUint32(20, true);
      const pad = (4 - (metaLen % 4)) % 4;
      const metaStart = 24;
      const metaEnd = metaStart + metaLen;
      const jpegStart = metaEnd + pad;
      if (bytes.byteLength !== jpegStart + jpegLen) {
        throw new Error("templates_length_mismatch");
      }

      const metaBytes = bytes.subarray(metaStart, metaEnd);
      if (cardCount === 0) {
        engine = WasmEngine.from_atlas(metaBytes, new Uint8Array(0), 0, 0, cols, msg.endpoint);
      } else {
        const jpegBytes = bytes.subarray(jpegStart, jpegStart + jpegLen);
        const atlas = await decodeToRgba(
          new Blob([jpegBytes], { type: "image/jpeg" }),
          { colorSpaceConversion: "none", premultiplyAlpha: "none" },
        );
        engine = WasmEngine.from_atlas(
          metaBytes,
          atlas.rgba,
          atlas.width,
          atlas.height,
          cols,
          msg.endpoint,
        );
      }
      self.postMessage({ type: "ready", cards: engine.card_count() });
    } catch (err) {
      self.postMessage({
        type: "init_error",
        message: err && err.message ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "recognize") {
    const { id, file, buffer } = msg;
    if (!engine) {
      self.postMessage({
        type: "result",
        id,
        ok: false,
        error: { error: "wasm_not_ready", message: "WASM engine is not initialized." },
      });
      return;
    }

    let decoded;
    let decodeMs = 0;
    try {
      const t0 = performance.now();
      const source = file || new Blob([buffer]);
      decoded = await decodeToRgba(source);
      decodeMs = performance.now() - t0;
    } catch {
      self.postMessage({
        type: "result",
        id,
        ok: false,
        error: {
          error: "image_read_failed",
          message: "The uploaded file could not be decoded as an image.",
        },
      });
      return;
    }

    try {
      const jsonText = engine.recognize_rgba_json(
        decoded.width,
        decoded.height,
        decoded.rgba,
        decodeMs,
      );
      const data = JSON.parse(jsonText);
      self.postMessage({ type: "result", id, ok: true, data });
    } catch (rawErr) {
      const text = typeof rawErr === "string" ? rawErr : (rawErr && rawErr.message) || String(rawErr);
      let errorObj;
      try {
        errorObj = JSON.parse(text);
      } catch {
        errorObj = { error: "recognition_failed", message: text };
      }
      self.postMessage({ type: "result", id, ok: false, error: errorObj });
    }
  }
};
