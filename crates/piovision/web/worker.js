import init, { WasmEngine } from "/assets/__WASM_JS_HASH__/piovision_wasm.js";

let engine = null;

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === "init") {
    try {
      const templatesUrl = msg.templatesVersion
        ? `/v1/templates/${encodeURIComponent(msg.templatesVersion)}/templates.bin`
        : "/v1/templates.bin";
      const [, templatesRes] = await Promise.all([
        init({ module_or_path: "/assets/__WASM_BG_HASH__/piovision_wasm_bg.wasm" }),
        fetch(templatesUrl),
      ]);
      if (!templatesRes.ok) {
        throw new Error(`templates_fetch_failed:${templatesRes.status}`);
      }
      const buf = await templatesRes.arrayBuffer();
      engine = new WasmEngine(new Uint8Array(buf), msg.endpoint);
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
    const { id, buffer } = msg;
    if (!engine) {
      self.postMessage({
        type: "result",
        id,
        ok: false,
        error: { error: "wasm_not_ready", message: "WASM engine is not initialized." },
      });
      return;
    }
    try {
      const jsonText = engine.recognize_json(new Uint8Array(buffer));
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
