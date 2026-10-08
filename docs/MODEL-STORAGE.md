---
title: "LayerFerry 模型資料目錄"
documentType: "Reference"
version: "V0.4"
createdDate: "2026-10-07"
lastUpdated: "2026-10-08"
status: "OLMoE、Qwen3 MoE 與 Flash-Next 實驗支援"
author: "Codex"
---

# 模型專屬目錄

每個模型使用 `models/<基礎模型發布者>/<模型名稱>/`，量化檔案依量化發布者及配方分開。模型 alias 由 profile 指定，不由資料夾名稱決定。權重、tokenizer、prepared 索引及本機 reports 不加入 Git。

OLMoE 與 Qwen3 的完整 GGUF 都已下載、通過整檔 hash 並實際生成。Flash-Next 的兩分片與 tokenizer 也已下載並驗證，實際問答結果保存於本機 reports/flash-next-support/。OLMoE 是第三方 bartowski 量化；Qwen 是 Qwen 官方 GGUF repo。各模型的 sidecar 分開驗證，避免混用 tokenizer。

```text
models/
  allenai/OLMoE-1B-7B-0924-Instruct/
    prepared/
    quantized/bartowski/Q4_K_M/
      OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
      tokenizer/
      download-manifest.json
  Qwen/Qwen3-30B-A3B/
    quantized/Qwen/Q4_K_M/
      Qwen3-30B-A3B-Q4_K_M.gguf
      tokenizer/
      prepared/
      download-manifest.json
  Qwen/Qwen3.8-Flash-Next/
    quantized/ISTA-DASLab/Q2_0/
      Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
      Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf
      tokenizer/
      prepared/
      download-manifest.json
```

`checkpoint/` 可保留官方原始權重供另行品質評估，執行此版本不要求下載 BF16 / Safetensors。若有不同 revision，應指定獨立 local_path，不覆寫已確認來源。

# 固定下載與設定

| 模型 | GGUF 來源 | Profile / adapter |
|---|---|---|
| OLMoE-1B-7B-0924-Instruct | [bartowski GGUF](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF) | default.yaml / hybrid-native.yaml；olmoe |
| Qwen3-30B-A3B | [Qwen 官方 GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) | qwen3-moe-gpu.yaml / qwen3-moe-hybrid.yaml；qwen3moe |
| Qwen3.8-Flash-Next | [ISTA-DASLab GSQ-RCO Q2_0](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | qwen38-flash-next-gpu.yaml；qwen4exp，實驗支援 |

在專案根目錄執行：

```powershell
.\.venv\Scripts\python.exe scripts\download_model.py
.\.venv\Scripts\python.exe scripts\download_model.py --model qwen3-30b-a3b-q4km
.\.venv\Scripts\python.exe scripts\download_model.py --model qwen38-flash-next-gsq-q2
```

`configs/model-catalog/` 固定 repo、revision、檔名、大小、SHA256 和 tokenizer 資產。Downloader 保留 .part 續傳，驗證整檔與 sidecar 後才原子寫入 download-manifest.json。原 OLMoE 預設下載維持相容。

Qwen GGUF 為 18,556,685,824 bytes（17.28 GiB），revision `e4d4bafdfb96a411a163846265362aceb0b9c63a`，實際 SHA256 `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`。官方 tokenizer 使用 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`；資產 hash 均保存在 catalog。

# 索引、RAM 與 GPU 的責任

| 項目 | 內容與生命週期 |
|---|---|
| GGUF / tokenizer | 不可變來源檔案，各自保存來源與指紋 |
| prepared manifest | 驗證後的 metadata、shape / type / bytes、expert slice 和 layout；可重新產生 |
| RAM ExpertStore | 完整 packed experts 的自有不可變 buffer，生成不依賴 SSD 按需讀取 |
| GPU Model | 非專家權重，OLMoE / Qwen3 使用 FP16，Flash-Next 參考路徑使用 FP32 |
| PLE 查表 | Flash-Next 獨立唯讀 mapping，只反量化被請求的列，不展開整張表 |
| GPU ExpertCache | 有界 packed slots，依事件及租約防止覆寫使用中的專家 |
| GPU 工作區 | 有界反量化與 expert 暫存，dtype 與模型 compute_dtype 一致 |
| CPU backend | 逐 tile reference 或原生量化運算，有界 scratch；不保存整份 FP32 experts |
| KV state | 每個請求獨立，結束、取消、失敗後清理 |

OLMoE / Qwen3 prepared schema_version 為 2，新增明確 head_dim 與 norm_topk_prob；expert byte layout_version 仍為 1。Flash-Next 使用 schema_version 3，加入完整 shards 指紋與 architecture_params。模型識別包含實際 GGUF SHA256、量化資訊、layout version 與計算 dtype。不同模型不可沿用舊 cache slots。

容量不只看 GGUF 大小：另計非專家展開、host 複製峰值、packed cache / scratch、KV 舊新張量共存、GQA / attention / logits 暫存、CPU / pinned buffers 與安全餘量。Qwen KV 按 head_dim=128 計算，不能用 hidden_size / num_heads=64 代替。

# 格式與 tokenizer 支援邊界

GGUF 是容器。Registry 接受 olmoe、qwen3moe 與實驗 qwen4exp，profile adapter 與檔案 architecture 必須一致。Loader 檢查 GGUF v3 little-endian、全部 tensor 名稱 / shapes / types、offset / bounds / alignment 及完整 hash。

已實作 F32、F16、Q4_K、Q6_K tensors；本次 Qwen 實際出現 F32 / Q4_K / Q6_K。Q4_K_M 是混合量化配方，不能把全部 tensor 當作 Q4_K。這是 OLMoE / Qwen3 的支援範圍。Flash-Next 專家接受 Q2_0 / F16 / F32，常駐權重額外接受 catalog 使用的 BF16、Q3_K、Q4_0、Q5_0、Q5_K、Q8_0、IQ4_NL、IQ4_XS；PLE 表按需解碼。其他 routed expert encodings 明確拒絕，不能將 IQ3_S 直接代入此 profile。

各 adapter 共用 vocabulary、BPE merges、padding 和 EOS 比對，再套各自政策：

- OLMoE 保留既有 special_tokens_map.json 與不重新正規化的 top-k 路由。
- Qwen 需要 config.json、tokenizer.json、tokenizer_config.json、merges.txt、vocab.json；官方未提供 special_tokens_map.json，所以不虛構此檔。
- Qwen budget 與生成共用 enable_thinking=False chat template，並驗證 im_start / im_end / think 等 token。
- Sidecar 必須與 GGUF 的 head dimension、expert width、GQA、RoPE、norm 和模型設定一致；目前不支援 scaled RoPE、sliding window 或 dense MLP 層變體。

`src/layerferry/models/` 是程式；根目錄 `models/` 是模型資料。GGUF reader 使用 [官方 gguf Python 套件](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py)，模型 forward 與專家計算由 LayerFerry / PyTorch / optional native CPU backend 執行。

Flash-Next 的 66.42 GB 完整分片、混合量化、512 context 初始設定、FP32 運算與測試限制見 [Flash-Next 說明](FLASH-NEXT.md)。

完整結果與限制见 [Qwen 支援報告](QWEN3-MOE-IMPLEMENTATION.md)；原版本證據見 [IMPLEMENTATION.md](IMPLEMENTATION.md)。

# 變更記錄

| 版本 | 日期 | 說明 |
|---|---|---|
| V0.1 | 2026-10-07 | 每模型獨立的 checkpoint / prepared / quantized 目錄 |
| V0.2 | 2026-10-07 | GGUF 優先與 packed 儲存 |
| V0.3 | 2026-10-08 | 固定 model catalog、Qwen 獨立資產與 adapter、schema v2、明確 head dimension 容量 |
| V0.4 | 2026-10-08 | Flash-Next qwen4exp、完整兩分片、GSQ-RCO Q2_0、按需 PLE 表與 FP32 參考運算 |
