# Flash-Next source references

The tensor equations follow the public qwen4exp GGUF model graph and the GSQ-RCO Q2_0 byte contract. N-gram oracle vectors in `tests/fixtures/flash_hash_oracle.json` were extracted from Strata's `src/kernels/ple_oracle_vectors.inc` at commit `6f32ec0` for independent validation. The associated MIT notice is retained in `Strata-MIT.txt`.

LayerFerry executes its own Torch model and expert cache. It does not import, execute, or package Strata's runtime binaries.
