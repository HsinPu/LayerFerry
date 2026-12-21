pub(crate) const PROFILE: &str = "tiny-qwen4-v1";
pub(crate) const TINY_DIR: &str = "Tiny-Qwen4";
pub(crate) const CONFIG: &str = "config.json";
pub(crate) const GENERATION: &str = "generation_config.json";
pub(crate) const WEIGHTS: &str = "model.safetensors";
pub(crate) const FILES: [(u64, &str); 3] = [
    (
        3254,
        "d864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81",
    ),
    (
        201,
        "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    ),
    (
        10944512,
        "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f",
    ),
];
pub(crate) const CSV_HASH: &str =
    "8ab6dc1eb8ac6b3cc2b2fd7f95b88b3a40eb24a8c73782d9f2b4a8f8dd5dc275";
pub(crate) const MODEL_ID: &str =
    "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805";
pub(crate) const VOCAB: usize = 248_320;
pub(crate) const SEPARATOR: u32 = 248_044;
pub(crate) const STOPS: [u32; 2] = [SEPARATOR, 248_046];
