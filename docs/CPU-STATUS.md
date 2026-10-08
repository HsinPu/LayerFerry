> 歷史記錄：本文件保存先前 OLMoE／Qwen3／CPU 的設計或交付證據。第一版目前僅支援 Qwen3.8-Flash-Next；舊模型與 CPU hybrid 未啟用。現行範圍見 [README](../README.md) 與 [第一版驗收](FLASH-NEXT-V1.md)。

# CPU expert implementation status

設計見 [CPU-HYBRID.md](CPU-HYBRID.md)，實際範圍、數據和限制見 [CPU-REPORT.md](CPU-REPORT.md)。GPU-only 預設保留；CPU 可由 `start_layerferry_cpu.bat` 啟動。

- [x] A：layer expert seam／原始路由合併。
- [x] B：有界 FP32 CPU reference；managed B1 workspace 977,408 bytes。
- [x] C：同步混合 decode、GPU hit reservations；真實 GGUF 載入／生成。
- [x] D：固定 ggml 來源、SHA256／ABI 驗證的 native Q4_K／Q6_K DLL、獨立 Q8_K oracle 與取消測試。
- [x] E：有界 event-controlled overlap、CPU future／兩 pinned rings、生命週期清理；Nsight 確認小幅真實 device overlap，完整收集限制明列。
- [x] F 第一輪：冷9profiles×3、熱3profiles×3、五任務35decode位置品質、16層固定route replay、worker8／12／16 system-placement、RAM／VRAM、API／網頁證據與政策決定。

首輪選 native8／75% CPU miss／overlap／2GiB cache 的獨立啟動 profile；僅限短 OLMoE workload。Python完整339tests、前端27tests與正式build通過；真實API7checks與Chat／Monitor／About瀏覽器9checks通過。最終receipt與截圖見CPU-REPORT。

## 保留後續

- [ ] Auto：未校準長度／路由／cache buckets，`auto` 明確拒絕，不冒充已啟用。
- [ ] 完整thread曲線、長prompt／output矩陣與可靠p95 layer latency。
- [ ] NUMA placement、RAM first-touch、GPU locality、單node／雙socket對照。
- [ ] CPU錯誤自動GPU重算、更多GGUF types／模型adapter／Flash-Next／CPU prefill。

Execution modes 是 `gpu_only`／`hybrid`；`reference_fp32`／`ggml_quant` 是 backend。CPU miss fraction100%／cache0只將decode專家分配CPU，prefill、attention和非專家層仍在GPU。工作區是有界managed範圍，不含模型packed權重、allocator、OS thread stacks。
