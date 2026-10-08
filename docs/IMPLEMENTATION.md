> 歷史記錄：本文件保存先前 OLMoE／Qwen3／CPU 的設計或交付證據。第一版目前僅支援 Qwen3.8-Flash-Next；舊模型與 CPU hybrid 未啟用。現行範圍見 [README](../README.md) 與 [第一版驗收](FLASH-NEXT-V1.md)。

# LayerFerry 0.1.0 實作與測試報告

2026-10-07。使用者授權建立引擎、下載模型、實際載入及推理。程式在 `C:\Users\win10\Desktop\LayerFerry`，使用獨立 `.venv`；模型與測試產物保存在專案內。

## 已交付

- 自行實作 OLMoE attention、RMSNorm、RoPE、router/top-k、專家合併、KV 和 sampling。正式推理不呼叫 llama.cpp，也不由 Transformers 執行完整模型。
- GGUF v3 little-endian 讀取、來源 SHA256／revision、維度／tensor type／bounds 驗證。完整專家在 RAM 保留 owned packed bytes；GPU 僅有非專家 dense weights、packed cache、單專家工作區和 KV。
- 支援 F32／F16／Q4_K／Q6_K。GPU 反量化使用分塊 Torch 運算，FP16 專家工作區 12 MiB；沒有長期保存全部 FP16 專家。
- Per-layer LRU、prefill cold bypass、零快取、租約防覆寫、同步搬移，以及通過事件存活測試的可選非同步搬移。預設同步、2 GiB cache。
- Chunked prefill、逐 token decode、EOS／文字 stop、seed、取消、每請求獨立 KV；有效 context 2048，模型原生 4096。
- OpenAI 文字 Chat Completions、models、SSE、usage、錯誤格式。單一 GPU worker，最多四個等待請求；取消後可處理下一個請求。
- Chat／Monitor／About；本機對話與 sampling 保存、Markdown、文字附件、匯出、停止。Monitor 使用實際 NVML／psutil／引擎統計，未提供的指標顯示 N/A。
- 本機啟動、環境安裝、模型下載、完整測試與真實驗證腳本；Python 與 npm 依賴鎖已保存。

## 環境與模型

| 項目 | 實測內容 |
| --- | --- |
| GPU | RTX 2080 Ti，22528 MiB，sm75 |
| Python／Torch | 3.12.10／2.6.0+cu124 |
| gguf／Transformers | 0.19.0／4.51.3 |
| GGUF | OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf |
| 來源 | bartowski/OLMoE-1B-7B-0924-Instruct-GGUF |
| revision | 7448e4317d367a3d6838fe367fe996758da6fc6e |
| 檔案大小 | 4,213,513,024 bytes |
| SHA256 | 3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe |
| 結構 | 16 layers，64 experts/layer，top-8，1024 experts |
| 真實 tensors | 195 個，F32／Q4_K／Q6_K |
| RAM packed experts | 3,900,702,720 bytes |
| GPU nonexpert FP16 | 953,421,824 bytes |

官方 tokenizer 固定來源 revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`；5 個配套檔案 hash、50,281 token ID、23 個 UNUSED padding、50,009 條 ordered BPE merges 已與 GGUF 一致性驗證。對話使用配套 tokenizer 的官方 chat_template，角色標記可以是多個 token。

## 測試證據

| 檢查 | 結果／證據 |
| --- | --- |
| Python 回歸 | 119 passed；含 GPU cache、量化、HF toy logits、API 契約、TCP 取消與 worker teardown |
| 前端 | 17 passed，TypeScript 檢查與 Vite build 成功 |
| 真實量化 | 9 個完整 expert projection 的 FP32 最大誤差 0；FP16 與 gguf NumPy oracle 完全一致；`reports/quant-parity.json` |
| Tokenizer | 完整來源與 ID／merges 驗證；`reports/tokenizer-validation.json` |
| 獨立生成參考 | 同 GGUF、相同 35 prompt IDs、相同 8 output IDs，與 llama.cpp CPU native quant 結果一致；reports/reference.json |
| 模型生成 | 同一 prompt 的零快取、2 GiB 快取、非同步分塊設定輸出一致；`reports/model-validation.json` |
| 真實 API | OpenAI SDK JSON、raw SSE、SDK SSE、context 400、取消及下一請求、discovery／metrics；`reports/live-api.json` |
| 真實網頁 | Chat 回覆、停止、對話／sampling 保存、Monitor／About、console 無錯誤；reports/live-ui.json 和 reports/screenshots |
| LiteLLM 客戶端 | 既有容器的 `litellm.completion` 直接轉送成功，model 正確、usage 22+4；`reports/litellm-client.json` |

HF toy 對照驗證整段、分塊及單 token cached attention/router/logits，容差 rtol=1e-5／atol=1e-6。真實量化核使用獨立 CPU NumPy oracle。真實模型生成一致性不代表已完成品質 benchmark、所有任務或最大 context 測試。

Python suite 有一個 Starlette 對 httpx TestClient 的棄用提示；目前官方 OpenAI SDK、httpx 0.28.1 與真實 TCP 測試成功。

## 首次生成速度

`reports/first-inference.json`：35 prompt tokens，8 個輸出 tokens，temperature=0、seed=42，2 GiB cache，chunk 128，同步搬移。

回答：`The capital of France is Paris. It`（8 token 上限，finish_reason=length）。

| 指標 | 結果 |
| --- | --- |
| 載入 | 33.38 秒 |
| Prefill | 10.55 秒，3.32 tokens/s |
| Decode | 7 次模型 decode steps／8.96 秒，0.78 steps/s |
| 首段文字 | 10.56 秒 |
| 請求總時間 | 19.51 秒 |
| Torch peak allocated VRAM | 2.68 GiB |
| 反量化 | 12.84 秒 |
| H2D CUDA copy | 0.56 秒 |
| CPU staging | 3.14 秒 |

Decode 速度以實際模型 forward 次數計算；第一個輸出 token 由 prefill 的最後 logits 取樣，不能把這個數字和其他引擎的 output tokens／wall-time 定義直接比較。這是短請求的架構驗證結果，沒有統計重複測量；快取／async／分塊測試也用於正確性驗證，不作速度排名。

目前主要成本在逐專家反量化、Torch 核心啟動與 CPU staging；packed cache 命中只省 H2D，仍需反量化。下一階段可做融合量化矩陣核心、批次專家運算與預取，之後再適配 Flash-Next。

載入前另檢查保守 RAM 預算（檔案大小兩倍加 1 GiB），不足時在 owned copy 前拒絕。最後重啟後的實際生成、Idle context/KV 清理證據在 reports/final-startup.json；Ctrl+C 已觀察完整 application shutdown。

## 使用與重現

雙擊 `start_layerferry.bat`，開啟 `http://127.0.0.1:8082/`。啟動設定在 `configs/default.yaml`。Ctrl+C 停止；HTTP drain 上限 5 秒，GPU worker 完成取消／清理後卸載模型。

```powershell
.\test_layerferry.bat
.\.venv\Scripts\python.exe scripts/validate_quant.py
.\.venv\Scripts\python.exe scripts/validate_model.py
# 服務啟動後
.\.venv\Scripts\python.exe scripts/validate_live_api.py
```

未實作：跨請求 prefix cache、並行 GPU decode、TP／多 GPU、Flash-Next、工具呼叫、思考、圖片、Responses、MTP、DFlash。安裝腳本已檢查語法且依賴在此機器實際安裝；沒有在另一台乾淨 Windows 重建環境。
