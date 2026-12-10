use std::path::Path;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_wasm_bundle)");
    let js = Path::new("web/pkg/piovision_wasm.js");
    let wasm = Path::new("web/pkg/piovision_wasm_bg.wasm");
    println!("cargo:rerun-if-changed={}", js.display());
    println!("cargo:rerun-if-changed={}", wasm.display());
    if js.exists() && wasm.exists() {
        println!("cargo:rustc-cfg=has_wasm_bundle");
    }
}
