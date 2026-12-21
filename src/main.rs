fn main() -> std::process::ExitCode {
    layerferry::entry(
        std::env::current_exe(),
        std::env::args_os().skip(1).collect(),
    )
    .into()
}
