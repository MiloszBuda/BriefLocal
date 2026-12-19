use std::fs;
use std::path::PathBuf;

fn main() {
    // In debug builds (`cargo check`, `cargo test`, dev mode), allow checking/testing the Rust
    // crate without first running the heavy PyInstaller sidecar build. Release builds always
    // strictly require the real compiled sidecar under `src-tauri/binaries/`.
    let mut created_placeholder: Option<PathBuf> = None;

    let profile = std::env::var("PROFILE").unwrap_or_default();
    if profile != "release" {
        if let Ok(target) = std::env::var("TARGET") {
            let ext = if target.contains("windows") { ".exe" } else { "" };
            let bin_dir = PathBuf::from("binaries");
            let sidecar_path = bin_dir.join(format!("brieflocal-backend-{target}{ext}"));
            if !sidecar_path.exists() {
                if fs::create_dir_all(&bin_dir).is_ok()
                    && fs::OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(&sidecar_path)
                        .is_ok()
                {
                    created_placeholder = Some(sidecar_path);
                }
            }
        }
    }

    tauri_build::build();

    // Clean up any temporary debug placeholder after `tauri_build::build()` succeeds so
    // `src-tauri/binaries/` stays clean and never contains a dummy file.
    if let Some(path) = created_placeholder {
        let _ = fs::remove_file(&path);
        if let Some(parent) = path.parent() {
            let _ = fs::remove_dir(parent);
        }
    }
}
