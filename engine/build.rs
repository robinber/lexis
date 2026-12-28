//! Build the C++ inference layer and link it with the pinned llama.cpp.
//!
//! `LEXIS_NATIVE_DIR` selects a preconfigured CMake tree, which is how the
//! CUDA image shares its objects with stand-alone ABI tests. Without it the
//! script configures a CPU build of the llama.cpp submodule in Cargo's output
//! directory.
#![forbid(unsafe_code)]
use std::{
    env,
    error::Error,
    ffi::OsString,
    fs::{self, OpenOptions},
    path::PathBuf,
    process::Command,
};

fn cmake(command: &mut Command, action: &str) -> Result<(), Box<dyn Error>> {
    let status = command
        .status()
        .map_err(|error| format!("cannot run cmake to {action}: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cmake failed to {action} ({status})").into())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-env-changed=LEXIS_NATIVE_DIR");
    println!("cargo::rerun-if-changed=csrc");
    println!("cargo::rerun-if-changed=CMakeLists.txt");
    let source =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing CARGO_MANIFEST_DIR")?)
            .canonicalize()?;
    let preconfigured = env::var_os("LEXIS_NATIVE_DIR");
    let dir = match &preconfigured {
        Some(dir) => PathBuf::from(dir).canonicalize()?,
        None => {
            let dir =
                PathBuf::from(env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?).join("native");
            fs::create_dir_all(&dir)?;
            dir
        }
    };
    // Serialize concurrent Cargo invocations sharing the tree while reading
    // cache metadata, running CMake, and inspecting build outputs.
    let build_lock = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(dir.join(".lexis-build.lock"))?;
    build_lock.lock()?;

    let mut configure = Command::new("cmake");
    configure.arg("-S").arg(&source).arg("-B").arg(&dir);
    if preconfigured.is_some() {
        let cache = dir.join("CMakeCache.txt");
        println!("cargo::rerun-if-changed={}", cache.display());
        let configured_source = fs::read_to_string(&cache)?
            .lines()
            .find_map(|line| line.strip_prefix("CMAKE_HOME_DIRECTORY:INTERNAL="))
            .map(PathBuf::from)
            .and_then(|path| path.canonicalize().ok());
        if configured_source.as_deref() != Some(source.as_path()) {
            return Err("LEXIS_NATIVE_DIR was configured for a different source tree".into());
        }
    } else {
        let llama = source.join("llama.cpp");
        let dot_git = llama.join(".git");
        if !dot_git.exists() {
            return Err(
                "run `git submodule update --init engine/llama.cpp`, or set LEXIS_NATIVE_DIR to a configured CMake tree"
                    .into(),
            );
        }
        println!("cargo::rerun-if-changed={}", dot_git.display());
        if dot_git.is_file()
            && let Ok(content) = fs::read_to_string(&dot_git)
            && let Some(gitdir) = content.trim().strip_prefix("gitdir:").map(str::trim)
            && let Ok(head) = llama.join(gitdir).join("HEAD").canonicalize()
        {
            println!("cargo::rerun-if-changed={}", head.display());
        }
        let mut checkout = OsString::from("-DLLAMA_CPP_DIR=");
        checkout.push(&llama);
        configure
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .arg(checkout)
            .arg("-DGGML_CUDA=OFF");
    }
    // Repeat the source checks in case the checkout changed since setup.
    cmake(&mut configure, "configure the inference engine")?;
    cmake(
        Command::new("cmake").arg("--build").arg(&dir).args([
            "--target",
            "lexis_llama",
            "--parallel",
            &env::var("NUM_JOBS")?,
        ]),
        "build the inference engine",
    )?;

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
