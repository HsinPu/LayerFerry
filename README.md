# LayerFerry

讓 MoE 模型的量化專家保存在 RAM，GPU 只快取部分專家，並提供本機聊天介面與 OpenAI 相容文字 API。

LayerFerry 使用 Python、PyTorch CUDA 和 FastAPI 執行自己的模型 forward、專家路由與快取；網頁使用 React／TypeScript，包含 **Chat、Monitor、About**。

**目前版本：0.2.4。第一版是可載入完整模型並生成短文字的參考實作，尚未優化速度。** 已驗證 Qwen3.8-Flash-Next Q2_0 的完整兩分片、實際 HTTP／SSE 推理及資源卸載；本機生成約 **0.1 token/s**。本版的範圍與驗收結果見 [第一版驗收](docs/FLASH-NEXT-V1.md)。

## 第一版支援範圍

| 項目 | 已支援內容 |
| --- | --- |
| 模型 | **Qwen3.8-Flash-Next**，adapter `qwen4exp` |
| 已驗證權重 | ISTA-DASLab GSQ＋RCO **Q2_0**，完整兩個 GGUF 分片 |
| 權重大小 | 66.42 GB（61.86 GiB）；模型檔不包含在 Git 儲存庫 |
| 運算 | 單一 NVIDIA GPU、FP32 參考計算、非思考文字生成 |
| 記憶體 | 自有不可變 packed RAM 專家、有界 GPU packed cache、按需讀取的 PLE mapping |
| 介面 | Chat、Monitor、About；OpenAI 文字 Chat Completions 與 SSE |
| 請求排程 | 一個 active GPU 請求，最多四個等待請求 |

模型來源為 [ISTA-DASLab 的 GSQ＋RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)，tokenizer 來自 [Qwen 官方模型](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)。下載來源、固定 revision、全部分片大小與 SHA256 記錄在 [model catalog](configs/model-catalog/qwen38-flash-next-gsq-q2.json)。下載和載入時均檢查完整性。

FP32 指運算精度，下載的檔案仍是混合量化 GGUF。Routed expert 後端接受 Q2_0／F16／F32，**完整模型僅驗證上述 Q2_0 配方**；IQ3_S 和其他 GGUF 配方尚未支援。模型架構與格式說明見 [Flash-Next 文件](docs/FLASH-NEXT.md)。

## 快速開始

目前安裝與完整模型驗證使用 **Windows x64**。先準備以下環境：

- Git、Python **3.12**，且可用 `py -3.12` 執行。
- Node.js 與 npm。鎖定的 Vite 要求 Node `^20.19.0` 或 `>=22.12.0`；本機驗證版本為 Node 24.15.0。
- 支援 PyTorch CUDA 12.4 的 NVIDIA 驅動。安裝腳本會檢查 CUDA 是否可用。
- 足夠的 RAM、VRAM 與磁碟空間。已驗證硬體為 **RTX 2080 Ti 22 GiB VRAM／128 GiB RAM**；其他容量尚未完成模型實測。兩分片下載需 66.42 GB，另需 Python／前端環境與建置空間。

在 PowerShell 執行：

```powershell
git clone https://github.com/HsinPu/LayerFerry.git
cd LayerFerry
.\setup_layerferry.bat
.\start_layerferry.bat
```

[安裝腳本](scripts/setup.ps1) 會建立專案內 `.venv`，安裝固定版本依賴與 PyTorch 2.6.0＋CUDA 12.4，下載及驗證唯一支援的模型／tokenizer，再建置網頁。模型保存在 `models/Qwen/Qwen3.8-Flash-Next/`，不需要手動合併 GGUF 分片。

等待終端顯示 **`Model ready`** 後，開啟 [本機網頁](http://127.0.0.1:8083/)。完整模型首次載入實測約 **7.4 分鐘**，包含整檔 hash、RAM copy 與 GPU 權重解碼。使用 **Ctrl+C** 停止服務並卸載資源。

已完成安裝後，只需執行 `start_layerferry.bat`。它使用 [Flash-Next 啟動設定](configs/qwen38-flash-next-gpu.yaml)；`start_qwen38_flash_next.bat` 是相同入口。

## Chat、Monitor、About

- **Chat**：文字串流、Markdown／程式碼、對話保存與切換、改名／刪除、編輯／重試／重新生成、context 預算、文字附件、JSON 備份還原及停止生成。對話保存在目前瀏覽器；未送出的草稿不包含在備份內。
- **Monitor**：引擎與佇列狀態、prefill／decode 速度、GPU／CPU／RAM、專家快取、傳輸和近期請求指標。硬體不可讀欄位顯示 N/A。
- **About**：實際模型、revision、量化／運算精度、有效 context、快取設定、能力與 API 接入資料。

網頁與 API 共用同一推理 worker。詳細行為及契約見 [網頁與 API 文件](docs/WEB-API.md)。

## OpenAI 相容 API

| 項目 | 值 |
| --- | --- |
| Base URL | `http://127.0.0.1:8083/v1` |
| Model ID | `layerferry-qwen38-flash-next-q2` |
| 本機驗證 | 預設綁定 `127.0.0.1`，未啟用 API key 驗證；SDK 可填 `local` |

支援 `/v1/models`、文字 `/v1/chat/completions`、SSE、usage、stop、seed、temperature／top-p，以及 `top_k` 擴充參數。

安裝環境包含 OpenAI Python SDK，可直接測試：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8083/v1",
    api_key="local",
    timeout=1800.0,
)

response = client.chat.completions.create(
    model="layerferry-qwen38-flash-next-q2",
    messages=[{"role": "user", "content": "你好"}],
    temperature=0,
    max_tokens=8,
)
print(response.choices[0].message.content)
```

串流請求可使用 `stream=True`；如需最終 token 用量，加入 `stream_options={"include_usage": True}`。輸入與輸出 token 預算超過有效 context 時回傳 400；舊模型 ID 回傳 404；未實作能力會明確拒絕。

## 設定與已知限制

[預設設定](configs/default.yaml) 與 [Flash-Next profile](configs/qwen38-flash-next-gpu.yaml) 保持一致：

| 設定 | 預設值 |
| --- | --- |
| `runtime.max_context` | 512 tokens，包含輸入與輸出 |
| `runtime.prefill_chunk_tokens` | 8 |
| `expert_cache.capacity_gib` | 0.5 GiB packed cache |
| `model.compute_dtype` | `float32` |
| `transfer.async_copy` | `false` |
| `expert_execution.mode` | `gpu_only` |
| `serving.host`／`port` | `127.0.0.1`／`8083` |
| `runtime.active_requests`／`serving.queue_depth` | 1／4 |
| temperature／top-p／top-k | 0.6／0.95／20 |
| `sampling.max_tokens` | 128 |

一般 `.bat` 啟動讀取 Flash-Next profile；CLI 未指定 `--config` 時讀取 `configs/default.yaml`。修改設定後需重新啟動。temperature、top-p、top-k、seed 和輸出上限也可逐請求設定。

**完整模型目前只驗證短問答。** Runtime context 上限為 4096；模型 metadata 的原生 262144 tokens 不代表本引擎已驗證 256K。512 滿載、4096 長上下文與完整模型品質評估尚未完成。

CPU 負責 tokenizer、檔案、路由管理及傳輸；本版專家計算使用 GPU。以下功能尚未實作：

- CPU Q2_0 expert hybrid、跨請求 prefix cache、同時 GPU decode、多 GPU。
- MTP、DFlash、思考控制與 `reasoning_effort`。
- Tool calling、圖片輸入、OpenAI Responses API。
- 其他模型架構或其他 Flash-Next 量化配方。

OLMoE／Qwen3 的舊程式、profile、catalog 和測試參考保留在儲存庫中供開發使用，未註冊為可執行模型。舊模型與 CPU 啟動命令會回報退出支援。

## 架構

```mermaid
flowchart LR
    Main["主 GGUF 分片"] --> RAM["不可變 packed RAM 專家"]
    RAM --> Cache["有界 GPU packed 專家快取"]
    Cache --> Workspace["有界 FP32 反量化工作區"]
    Main --> Resident["GPU 常駐非專家權重"]
    PLE["PLE GGUF 分片"] --> Mapping["唯讀 mapping，按需取列"]
    Workspace --> Forward["PyTorch 模型 forward"]
    Resident --> Forward
    Mapping --> Forward
    Forward --> Worker["單一推理 worker 與等待佇列"]
    Worker --> API["FastAPI 文字 API"]
    API --> Web["Chat / Monitor / About"]
```

GPU 快取槽使用租約與 CUDA events 管理生命週期。每個請求獨立持有 KV／recurrent state，結束、取消、失敗及卸載時回收資源。完整模型的專家不展開成 FP16／FP32 常駐 RAM，PLE 表也不整張展開。

細節見 [架構](docs/ARCHITECTURE.md)、[模型儲存](docs/MODEL-STORAGE.md) 和 [Flash-Next 實作](docs/flash-next-implementation.md)。

## 驗證與重現

2026-10-08 第一版驗收：

| 檢查 | 結果與範圍 |
| --- | --- |
| Python | **404 passed**；包含量化 oracle、模型狀態、快取清理、設定與 API 契約 |
| 前端 | **117 passed**；TypeScript 與 Vite 正式 build 通過 |
| 瀏覽器 | **33 項通過**；使用真實 HTTP fixture，未執行 GPU 推理 |
| 完整模型 | 兩個 Q2_0 分片載入、短文字生成、HTTP／SSE、usage、舊模型拒絕及卸載通過 |
| 實際網頁 | 完整模型運行時導覽 Chat／Monitor／About，核對模型與設定，無 page errors |

完整模型實測使用上列 Windows 硬體與預設 profile。中文 SSE 案例為 13 prompt／8 completion tokens，載入 **446.70 秒**、請求 **205.77 秒**；回答因 8 token 上限截斷。這是短文字正確性 smoke test，不能作為長 context、完整品質或跨引擎效能比較。

在專案根目錄重跑自動檢查：

```powershell
.\test_layerferry.bat
```

瀏覽器流程預設使用已安裝 Chrome。重跑完整模型驗證前，先停止佔用 8083 的 LayerFerry：

```powershell
# 完整模型：算術 JSON 回應與中文 SSE，完成後自動卸載
.venv/Scripts/python.exe scripts/validate_model.py

# 只驗證中文 SSE
.venv/Scripts/python.exe scripts/validate_model.py --case greeting

# CLI 短問答
.venv/Scripts/python.exe -m layerferry infer --prompt "1+1=? Reply only the number." --max-tokens 4
```

原始測試收據、截圖和效能資料寫入本機 `reports/` 或 `web/test-results/`，由 Git 忽略；GitHub 上的驗收摘要見 [FLASH-NEXT-V1.md](docs/FLASH-NEXT-V1.md)。

## 專案目錄

```text
src/layerferry/
  models/          adapter、模型 forward、路由與 state
  weights/         GGUF 分片／來源／tokenizer 驗證與權重儲存
  backends/        GPU 反量化；歷史 CPU 計算參考
  memory/          容量、專家快取與工作區
  runtime/         生成、傳輸、排程與清理
  serving/         FastAPI 與文字 Chat Completions
  observability/   硬體與請求指標
web/               Chat、Monitor、About 與前端測試
configs/           通用設定與固定來源 model catalog
scripts/           安裝、下載與驗證
benchmarks/        歷史 CPU hybrid 測試工具，未列入本版 runtime
native/cpu/        保留的 native CPU 原始碼與第三方授權
tests/             單元、契約和小型模型 fixtures
docs/              現行架構、API、驗收摘要及歷史文件
models/            本機模型／tokenizer／prepared，Git 忽略
reports/           本機執行結果，Git 忽略
```

## 開發與貢獻

回報問題請使用 [GitHub Issues](https://github.com/HsinPu/LayerFerry/issues)，附上版本、模型配方、有效設定、硬體及可重現步驟。提交修改前閱讀 [AGENTS.md](AGENTS.md)，依修改範圍執行測試，再以 [Pull Request](https://github.com/HsinPu/LayerFerry/pulls) 提交。

儲存庫提交程式、測試、小型固定 oracle、model catalog 和文件。模型、tokenizer、prepared、原始 reports、logs、.venv、node_modules、建置產物、資料庫、`.env` 和金鑰均排除於 Git。

## 授權與來源

本儲存庫尚未指定 LayerFerry 自有程式碼的專案授權。隨附第三方來源與測試參考保留各自的授權及出處：

- Native CPU 開發參考使用的 ggml 原始碼：[MIT License](native/cpu/vendor/LICENSE) 與 [第三方說明](native/cpu/THIRD_PARTY_NOTICES.txt)。
- Flash-Next n-gram oracle：[來源說明](docs/notices/README.md) 與 [Strata MIT notice](docs/notices/Strata-MIT.txt)。
- 模型與 tokenizer：遵循各自來源模型的授權；權重未隨本儲存庫分發。

LayerFerry 執行自己的模型與專家快取，不匯入或打包 Strata runtime binaries。[Strata 網頁參考截圖](docs/references/strata-20261007/README.md) 僅記錄功能參考，其速度與設定屬於 Strata。
