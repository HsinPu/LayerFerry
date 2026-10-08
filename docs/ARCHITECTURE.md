---
title: "LayerFerry 第一版：Qwen3.8-Flash-Next"
version: "V0.8"
lastUpdated: "2026-10-08"
status: "第一版限定 Flash-Next；效能與長 context 待後續"
---

# 範圍與資料流

第一版只支援 Qwen3.8-Flash-Next，`qwen4exp` adapter、完整 GSQ＋RCO Q2_0 GGUF 兩分片。模型註冊、設定、下載和 loader 都拒絕其他架構，不提供舊模型 fallback。歷史 OLMoE／Qwen3 程式與數學 oracle 保留，沒有公開執行入口；本機權重保留。

`CLI／Chat／OpenAI API → Engine → 完整權重與 tokenizer 驗證 → 容量計畫 → Flash-Next forward → router → GPU expert dispatcher → sampling／SSE`。

## 儲存與執行

- Routed experts 保存在自有 immutable packed RAM，GPU 使用各層有界 LRU packed cache；miss 由 pinned staging 搬移，計算使用可重用 FP32 工作區。
- 非專家權重常駐 GPU；FP32 指運算精度，來源 GGUF 是混合量化。
- 第二分片 PLE 大型 N-gram 表留在檔案 mapping，按需取列；不得整表展開到 GPU。
- Flash forward 包含 HC／Gated Residual、GDN recurrent state、gated QSA／indexer、shared expert、PLE 和部分 RoPE。
- Prefill 逐 token 處理；chunk 不重設 recurrent state。Decode 從上一位置 state 繼續。
- 租約與 ready／done CUDA events 保護 cache slot／傳輸來源；取消、錯誤和卸載須清理 state、等待提交的工作、關閉 PLE mapping。
- CPU 處理 tokenizer、載入、路由管理和傳輸；本版只允許 `gpu_only` expert execution。保留的 CPU kernels 與 hybrid 演算法是未啟用的開發參考。

## 請求與 API

Chat、Monitor、About 和外部 OpenAI 文字 API 共用單一推理 worker。一次一個 active request，最多四個等待請求；各請求獨立 KV／GDN／PLE／indexer state，沒有跨請求 prefix cache。取消後安全完成清理再處理下一請求。

`/v1/models` 只列目前的 Flash-Next ID；其他 model ID 回傳 404。支援非串流／SSE、usage、stop、sampling、seed、取消；完整契約見 [WEB-API.md](WEB-API.md)。

## 預設與驗證

`EngineConfig()`、`configs/default.yaml` 與 `configs/qwen38-flash-next-gpu.yaml` 一致：FP32、512 context、0.5 GiB cache、prefill chunk 8、同步傳輸、8083。Loader 驗證完整分片、SHA256、bounds、layout、tensor shape／type、HF config、tokenizer ID／BPE merges 和 chat template。公開設定僅接受 Flash-Next 與 GPU-only。

每個新增量化 format 需 byte oracle 與數值參考；模型狀態需 chunk 等價、取消與清理測試；使用完整模型做 HTTP／SSE 實際生成。第一版驗收見 [FLASH-NEXT-V1.md](FLASH-NEXT-V1.md)，數學與實测見 [FLASH-NEXT.md](FLASH-NEXT.md)。

## 後續

目前是正確性參考路徑，完整模型約 0.1 token/s；不把此速度解讀為最終引擎效能。Kernel 融合、expert 批次化、prefill、快取策略、長 context 和完整品質評估保留後續。Runtime cap 4096，native 262144 metadata 不代表支援 256K。

CPU Q2_0 hybrid、同時 GPU decode、TP／多 GPU、prefix cache、MTP／DFlash、tool calling、思考控制、vision、Responses 未實作。歷史交付記錄見 [IMPLEMENTATION.md](IMPLEMENTATION.md)、[QWEN3-MOE-IMPLEMENTATION.md](QWEN3-MOE-IMPLEMENTATION.md)、[CPU-REPORT.md](CPU-REPORT.md)。
