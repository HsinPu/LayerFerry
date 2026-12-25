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
    if args == ["lab", "y07", "qsa"]
        || args == ["lab", "qsa", "replay"]
        || args == ["lab", "qsa", "window-infer"]
        || args == ["lab", "qsa", "window-cold"]
        || args == ["lab", "qsa", "window-q8"]
        || args == ["lab", "qsa", "window-tail"]
        || args == ["lab", "y07", "moe"]
        || args == ["lab", "y07", "ple"]
        || args == ["lab", "y07", "head"]
        || args == ["lab", "y07", "stops"]
        || args == ["lab", "y07", "gdn"]
        || args == ["lab", "y07", "rope"]
        || args == ["lab", "y07", "hc"]
        || args == ["lab", "y07", "norm"]
        || args == ["lab", "z05", "dispatch"]
        || args == ["lab", "z06", "retention"]
        || args == ["lab", "z07", "tails"]
        || args == ["lab", "t02", "rows"]
        || args == ["lab", "y06", "mapped"]
        || args == ["lab", "z07", "native"]
        || args == ["lab", "y06", "views"]
        || args == ["lab", "y11", "long"]
        || args == ["lab", "y11", "short"]
        || args == ["lab", "y03", "long"]
        || args == ["lab", "y03", "short"]
    {
        let result = if args[1] == "qsa" {
            if args[2] == "replay" {
                layerferry::workstation_qsa_replay()
            } else if args[2] == "window-q8" {
                layerferry::workstation_window_q8()
            } else if args[2] == "window-tail" {
                layerferry::workstation_window_tail()
            } else {
                layerferry::workstation_window(args[2] == "window-cold")
            }
        } else if args[1] == "y07" && args[2] == "qsa" {
            layerferry::workstation_qsa()
        } else if args[1] == "z05" {
            layerferry::workstation_z05()
        } else if args[1] == "z06" {
            layerferry::workstation_z06()
        } else if args[1] == "y06" && args[2] == "mapped" {
            layerferry::workstation_mapped()
        } else if args[1] == "z07" && args[2] == "native" {
            layerferry::workstation_native()
        } else if args[1] == "z07" {
            layerferry::workstation_z07()
        } else if args[1] == "y07" && args[2] == "moe" {
            layerferry::workstation_moe()
        } else if args[1] == "y07" && args[2] == "ple" {
            layerferry::workstation_ple()
        } else if args[1] == "y07" && args[2] == "head" {
            layerferry::workstation_head()
        } else if args[1] == "y07" && args[2] == "stops" {
            layerferry::workstation_stops()
        } else if args[1] == "y07" && args[2] == "gdn" {
            layerferry::workstation_gdn()
        } else if args[1] == "y07" && args[2] == "rope" {
            layerferry::workstation_rope()
        } else if args[1] == "y07" && args[2] == "hc" {
            layerferry::workstation_hc()
        } else if args[1] == "y07" {
            layerferry::workstation_norm()
        } else if args[1] == "t02" {
            layerferry::workstation_rows()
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
