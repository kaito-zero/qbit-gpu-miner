use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernel/qbit.cu");
    println!("cargo:rerun-if-env-changed=QBIT_NO_CUDA");

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx = out.join("qbit.ptx");

    if env::var("QBIT_NO_CUDA").is_ok() {
        fs::write(&ptx, "").unwrap();
        println!("cargo:warning=QBIT_NO_CUDA set: building without the GPU kernel");
        return;
    }

    let arch = env::var("QBIT_CUDA_ARCH").unwrap_or_else(|_| "compute_61".to_string());

    // nvcc needs a host compiler for preprocessing. On Windows cl.exe is often
    // outside PATH, so ask vswhere where the build tools live.
    let mut cmd = Command::new("nvcc");
    if cfg!(windows) && which_cl().is_none() {
        if let Some(bin) = find_msvc_bin() {
            let path = env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{};{}", bin.display(), path));
            println!("cargo:warning=using host compiler from {}", bin.display());
        }
    }
    let r = cmd
        .args(["-ptx", "-O3", "--use_fast_math", "-lineinfo", "-allow-unsupported-compiler"])
        .arg(format!("-arch={arch}"))
        .arg("kernel/qbit.cu")
        .arg("-o")
        .arg(&ptx)
        .output();

    match r {
        Ok(o) if o.status.success() => {
            println!("cargo:warning=built PTX for {arch}");
        }
        Ok(o) => {
            fs::write(&ptx, "").unwrap();
            println!(
                "cargo:warning=nvcc failed, GPU disabled: {}",
                String::from_utf8_lossy(&o.stderr).lines().take(5).collect::<Vec<_>>().join(" | ")
            );
        }
        Err(e) => {
            fs::write(&ptx, "").unwrap();
            println!("cargo:warning=nvcc not found ({e}), GPU disabled");
        }
    }
}

fn which_cl() -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path).map(|p| p.join("cl.exe")).find(|p| p.exists())
}

/// Locate the MSVC host-compiler directory through vswhere.
fn find_msvc_bin() -> Option<PathBuf> {
    let vswhere = PathBuf::from(
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\Installer\\vswhere.exe",
    );
    if !vswhere.exists() {
        return None;
    }
    let out = Command::new(&vswhere)
        .args(["-latest", "-products", "*", "-property", "installationPath"])
        .output()
        .ok()?;
    let root = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim().to_string());
    let vdir = root.join("VC").join("Tools").join("MSVC");
    let mut versions: Vec<PathBuf> = fs::read_dir(&vdir).ok()?.filter_map(|e| Some(e.ok()?.path())).collect();
    versions.sort();
    let newest = versions.pop()?;
    let bin = newest.join("bin").join("Hostx64").join("x64");
    if bin.join("cl.exe").exists() {
        Some(bin)
    } else {
        None
    }
}
