#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
#[path = "model/graph_pack.rs"]
mod graph_pack;
#[cfg(feature = "cuda")]
mod workstation;

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    #[cfg(feature = "cuda")]
    if args == ["lab", "y07", "norm"]
        || args == ["lab", "y06", "views"]
        || args == ["lab", "y11", "long"]
        || args == ["lab", "y11", "short"]
        || args == ["lab", "y03", "long"]
        || args == ["lab", "y03", "short"]
    {
        let result = if args[1] == "y07" {
            layerferry::workstation_norm()
        } else if args[1] == "y06" {
            layerferry::workstation_views()
        } else if args[1] == "y11" && args[2] == "long" {
            layerferry::workstation_q8_long()
        } else if args[1] == "y11" {
            layerferry::workstation_q8()
        } else {
            layerferry::workstation_state(args[2] == "short")
        };
        return match result {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{}", serde_json::json!(e));
                std::process::ExitCode::from(e.outer_exit)
            }
        };
    }
    #[cfg(feature = "cuda")]
    if matches!(args.as_slice(),[first,second,..] if first=="lab" && second=="cuda") {
        return workstation::entry(&args[2..]);
    }
    layerferry::entry(std::env::current_exe(), args).into()
}
