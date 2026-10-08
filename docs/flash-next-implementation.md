# Flash-Next GGUF support

Target: Qwen3.8-Flash-Next, ISTA-DASLab GSQ-RCO Q2_0, text-only experimental adapter `qwen4exp`.

The selected original-model quantization has two shards (66,423,878,624 bytes). The 28,800,138,432-byte PLE table is shared with the existing IQ3_S download and may be reused only after SHA256 verification. Routed experts stay as immutable packed RAM; GPU cache remains bounded. PLE rows are gathered from a read-only mapped file and never expanded as a whole tensor.

Delivery slices:
1. Pinned assets, complete shard validation, Q2_0 decoding, and lazy PLE row storage.
2. Explicit schema and Torch reference forward: gated residual streams, GDN recurrence, gated attention/QSA, hashed PLE, normalized routing and shared expert.
3. Tests for byte layouts, incomplete/corrupt shards, reference arithmetic, state/chunk continuity, and existing-model regression.
4. Actual load and generation with the downloaded Q2_0; reproducible config, launcher, and a local report under ignored `reports/`.

Initial scope: one text request at a time, short-context correctness tests on CUDA. No MTP, DFlash, vision or performance claim. Hybrid CPU dispatch must reject this adapter until its Q2_0 CPU backend has been verified. Source/config must not enable an unsupported architecture by aliasing it to Qwen3.

Primary sources: Qwen/Qwen3.8-Flash-Next; ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (ed59f92082b1e93c0e96d60a8b11aab089b52f09); mathematical GGUF graph in ggml-org/llama.cpp `qwen4exp.cpp`; Strata Q2_0 contract and N-gram/GDN fixtures. LayerFerry runs its own Torch forward and existing expert dispatcher.
