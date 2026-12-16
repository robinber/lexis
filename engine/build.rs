//! The default Rust workspace needs neither a C++ compiler nor model weights.
//! A native build uses an explicit, preconfigured CMake tree so Cargo and
//! stand-alone ABI tests share the same CUDA objects.
#![forbid(unsafe_code)]
use std::{
    env,
    error::Error,
    fs::{self, OpenOptions},
    path::PathBuf,
    process::Command,
};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-env-changed=LEXIS_NATIVE_DIR");
    println!("cargo::rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo::rerun-if-changed=csrc");
    println!("cargo::rerun-if-changed=CMakeLists.txt");
    if env::var_os("CARGO_FEATURE_NATIVE_GPU").is_none() {
        return Ok(());
    }

    let dir = env::var_os("LEXIS_NATIVE_DIR")
        .ok_or("configure engine/CMakeLists.txt and set LEXIS_NATIVE_DIR to its build directory")?;
    let dir = PathBuf::from(dir).canonicalize()?;
    // Serialize concurrent Cargo invocations sharing LEXIS_NATIVE_DIR while
    // reading cache metadata, running CMake, and inspecting build outputs.
    let build_lock = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(dir.join(".lexis-build.lock"))?;
    build_lock.lock()?;

    let cache = dir.join("CMakeCache.txt");
    println!("cargo::rerun-if-changed={}", cache.display());
    let source =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing CARGO_MANIFEST_DIR")?)
            .canonicalize()?;
    let configured_source = fs::read_to_string(&cache)?
        .lines()
        .find_map(|line| line.strip_prefix("CMAKE_HOME_DIRECTORY:INTERNAL="))
        .map(PathBuf::from)
        .and_then(|path| path.canonicalize().ok());
    if configured_source.as_deref() != Some(source.as_path()) {
        return Err("LEXIS_NATIVE_DIR was configured for a different source tree".into());
    }
    // Repeat the source checks in case the checkout changed since setup.
    let configured = Command::new("cmake")
        .arg("-S")
        .arg(&source)
        .arg("-B")
        .arg(&dir)
        .status()?;
    if !configured.success() {
        return Err(format!("native engine configuration failed ({configured})").into());
    }
    let status = Command::new("cmake")
        .arg("--build")
        .arg(&dir)
        .args([
            "--target",
            "lexis_llama",
            "--parallel",
            &env::var("NUM_JOBS")?,
        ])
        .status()?;
    if !status.success() {
        return Err(format!("native engine build failed ({status})").into());
    }

    let lib = dir.join("lib");
    let archives = dir.join("lexis-archives.txt");
    let cuda_file = dir.join("lexis-cuda.txt");
    println!("cargo::rerun-if-changed={}", archives.display());
    println!("cargo::rerun-if-changed={}", cuda_file.display());
    println!("cargo::rustc-link-search=native={}", lib.display());
    for name in fs::read_to_string(&archives)?.lines() {
        let path = lib.join(format!("lib{name}.a"));
        if !path.is_file() {
            return Err(format!("missing native archive {}", path.display()).into());
        }
        println!("cargo::rustc-link-lib=static={name}");
    }
    let cuda = fs::read_to_string(&cuda_file)?;
    if !cuda.trim().is_empty() {
        println!("cargo::rustc-link-search=native={}", cuda.trim());
        for name in ["cudart", "cublas", "cublasLt", "cuda"] {
            println!("cargo::rustc-link-lib=dylib={name}");
        }
    }
    match env::var("CARGO_CFG_TARGET_OS")?.as_str() {
        "linux" => println!("cargo::rustc-link-lib=dylib=stdc++"),
        "macos" => println!("cargo::rustc-link-lib=dylib=c++"),
        _ => return Err("native inference supports Linux and macOS".into()),
    }
    Ok(())
}
