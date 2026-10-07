# CPU expert implementation status

The CPU/GPU design is in [CPU-HYBRID.md](CPU-HYBRID.md). Runtime remains GPU-only by default.

- [x] A: layer expert seam; 124 Python tests; commit `fffe656`.
- [x] B: bounded FP32 CPU reference; 54 backend tests and 80 focused tests including pending configuration/capacity contracts. Managed OLMoE B1 workspace is 977,408 bytes; BLAS/allocator headroom is separate.
- [x] C: synchronous mixed decode and hit reservations; full 244 Python tests passed. Actual GGUF loaded in 33.98s and generated 4 tokens; 160 CPU and 224 GPU expert groups completed across 48 decode layers. Proof: reports/cpu-reference-first.json. This functional sample is not a matched performance comparison.
- [ ] D: pinned-source native Q4_K/Q6_K backend and independent numerical tests.
- [ ] E: bounded event-controlled overlap, cancellation and timeline proof.
- [ ] F: matched quality/performance report, thread/topology tuning and calibrated policy decision.

Fixed allocation is the initial runtime policy. Automatic allocation cannot be enabled until calibrated quality and performance evidence exists.
Implementation simplifies planned modes to `gpu_only` / `hybrid`; `reference_fp32` and `ggml_quant` are backends. CPU-only decode comparison uses zero GPU cache and CPU miss fraction 1. Prefill remains GPU.
