use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_CUDA_OPS").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=LF_CUDA_SDK");
    println!("cargo:rerun-if-env-changed=INCLUDE");
    let sdk =
        PathBuf::from(env::var_os("LF_CUDA_SDK").expect("set LF_CUDA_SDK to CUDA 12.6 Update 3"));
    assert!(sdk.is_absolute());
    for file in ["bin", "include", "nvvm"] {
        let p = sdk.join(file);
        assert!(p.is_dir());
        println!("cargo:rerun-if-changed={}", p.display());
    }
    println!("cargo:rerun-if-env-changed=CC");
    let cl = PathBuf::from(env::var_os("CC").expect("activate MSVC x64"));
    assert!(cl.is_absolute() && cl.is_file() && cl.ends_with("cl.exe"));
    println!("cargo:rerun-if-changed={}", cl.display());
    let source = "src/cuda/ops.cu";
    println!("cargo:rerun-if-changed=src/cuda/gdn.cu");
    println!("cargo:rerun-if-changed=src/cuda/qsa.cu");
    println!("cargo:rerun-if-changed=src/cuda/moe.cu");
    println!("cargo:rerun-if-changed=src/cuda/edges.cu");
    println!("cargo:rerun-if-changed={source}");
    let nvcc = sdk.join("bin/nvcc.exe");
    let tag = Command::new(&nvcc)
        .arg("--version")
        .output()
        .expect("nvcc missing");
    assert!(
        tag.status.success() && String::from_utf8_lossy(&tag.stdout).contains("V12.6.85"),
        "expected nvcc 12.6.85"
    );
    let mut units = vec![(source, "ops.cubin")];
    if env::var_os("CARGO_FEATURE_CUDA_GRAPH_LAB").is_some() {
        println!("cargo:rerun-if-changed=src/cuda/graph.cu");
        units.push(("src/cuda/graph.cu", "graph.cubin"));
    }
    for (unit, file) in units {
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(file);
        let status = Command::new(&nvcc)
            .arg("-ccbin")
            .arg(cl.parent().unwrap())
            .args([
                "--use-local-env",
                "--cubin",
                "-arch=sm_75",
                "--fmad=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--ftz=false",
                unit,
                "-o",
            ])
            .arg(out)
            .status()
            .expect("cannot launch nvcc");
        assert!(status.success(), "sm_75 compilation failed");
    }
}
