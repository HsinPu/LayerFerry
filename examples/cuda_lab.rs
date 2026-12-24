//! Dedicated Windows process for experiments. No CPU inference fallback.
#[path = "../src/cuda/mod.rs"]
mod cuda;
#[cfg(feature = "cuda-graph-lab")]
#[path = "../src/model/graph_pack.rs"]
mod graph_pack;

fn main() -> std::process::ExitCode {
    match cuda::run(std::env::args().skip(1).collect()) {
        Ok(row) => {
            println!("{row}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("CUDA experiment failed: {error}");
            std::process::ExitCode::from(4)
        }
    }
}
