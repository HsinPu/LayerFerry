---
title: "LayerFerry：MoE 專家快取推理引擎架構規格"
version: "V0.7"
createdDate: "2026-10-07"
lastUpdated: "2026-10-07"
status: "已實作第一版；後續範圍見實作報告"
author: "Codex"
---

# 1. 概覽

LayerFerry 的第一版只支援 MoE。目標是把全部專家權重保留在 RAM，讓 GPU 常駐注意力、路由器與其他非專家權重，並用有限的 VRAM 快取專家。第一個交付標準是結果正確、記憶體有界、搬移成本可量測；速度目標由實測建立。

## 1.1 已確定的範圍

- 使用者選擇先用小型 MoE 驗證，再支援 Qwen3.8-Flash-Next。
- 使用者指定第一版支援 GGUF；取代先前以原始 Safetensors／完整 FP16 專家起步的規劃。
- 專案位置：`C:\Users\win10\Desktop\LayerFerry`。
- 第一版引擎／網頁已實作，OLMoE GGUF 已下載並實際載入、生成；目前能力與測試證據見 [IMPLEMENTATION.md](IMPLEMENTATION.md)。Qwen3 MoE 已新增獨立 adapter，完整載入與支援邊界見 [QWEN3-MOE-IMPLEMENTATION.md](QWEN3-MOE-IMPLEMENTATION.md)。本文件保留規格與後續擴充目標。
- 正式功能範圍包含 Chat、Monitor、About，以及 OpenAI 相容文字生成 API。
- 初期採 Python、PyTorch 和 llama.cpp 專案的 `gguf` Python 讀檔套件；單張 NVIDIA GPU、單一運行中的請求。Transformers 的 OLMoE 實作只作模型運算／tokenizer 對照，不負責自動管理專家快取。
- 第一個支援目標為 OLMoE 的 Q4_K_M GGUF。RAM 和 GPU 專家快取保留量化 block；計算時在有界 GPU 工作區反量化成 FP16，再執行矩陣運算。必要的 FP32 計算遵循模型參考實作。
- 第一版不代表任意架構或所有 GGUF 量化類型皆可執行。先驗證 GGUF v3 little-endian、OLMoE adapter 和指定檔案實際使用的 tensor types。

## 1.2 驗證模型與硬體

基礎模型為 `allenai/OLMoE-1B-7B-0924-Instruct`。官方模型卡標示約 7B 總參數、1B 啟用參數；該 checkpoint 設定為 16 層、每層 64 個專家、每個 token 選 8 個，原生 context 4096。它用來驗證推理流程，不作為 Flash-Next 的能力替代品。[模型卡](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct)、[checkpoint 設定](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/blob/main/config.json)

第一個候選檔案來自第三方量化發布者 `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF`：`OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf`，發布頁標示 4.21 GB、單一檔案。量化模型卡說明使用 llama.cpp b3772 和 imatrix；這不等於 AllenAI 官方發布量化版本，也不表示 LayerFerry 已完成支援。[量化模型卡](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF)、[Q4_K_M 檔案](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/blob/main/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf)

2026-10-07 本機讀取結果：RTX 2080 Ti，22528 MiB VRAM；系統 RAM 127.90 GiB。實際可用容量仍需在啟動時重新查詢。

4.21 GB 是 GGUF 檔案大小，不是整個程序的 RAM 或 VRAM 用量。初期將量化專家保存在 RAM，非專家權重在載入時轉成 GPU 所需的 FP16／FP32，另保留 KV、反量化工作區、暫存與框架餘量。小模型可能完整放入 GPU，因此必須人工限制專家快取，才能驗證 offload。原始 BF16 Safetensors 留作可選的品質參考或未來自行量化來源；第一版執行不要求下載它。

## 1.3 開發路線的取捨

| 路線 | 能掌控的部分 | 代價 | 決定 |
| --- | --- | --- | --- |
| Python／PyTorch 自建引擎，重用 GGUF reader | 模型適配、專家快取、量化 block 搬移、反量化與執行 | 需實作支援的 GPU 反量化；Python／小算子有額外成本 | 第一版採用，先求正確且記憶體有界 |
| 修改既有原生引擎或接入其低層運算核心 | 沿用成熟量化核心 | 模型結構、核心接口和授權需逐項確認 | 依 profiler 結果再評估 |
| 從零寫 C++／CUDA 引擎 | 全部執行流程 | tokenizer、attention、量化及測試工作量大 | 後續只實作已證明必要的核心 |

GGUF 是容器和量化 tensor 格式。`gguf` 讀檔套件可取得 metadata、shape、type、offset 與 packed bytes，也提供 NumPy 反量化參考；它本身不是 GPU 推理引擎。不能把讀檔成功、一般 PyTorch `linear` 或 `device_map="auto"` 當作完成量化專家快取。[官方 gguf 套件](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py)

LayerFerry 自行控制 RAM／GPU 專家快取與推理流程；llama.cpp 可作同一 GGUF 的外部驗證工具，不作為第一版的整體推理代理。初期「GPU 反量化＋FP16 運算」仍有反量化成本；融合量化矩陣核心是後續優化，不預先承諾達到 Strata 的速度。

## 1.4 CPU 專家計算與混合 decode

已實作 [CPU／GPU 混合規格](CPU-HYBRID.md) 的有界 FP32 reference 和固定來源 Q4_K/Q6_K 原生 CPU 核心。GPU 繼續執行非專家層與 Prefill；B1 Decode 的部分未命中專家可由 CPU 直接讀 RAM packed weights 計算，再依原路由權重合併。同步、非同步模式均有生命週期與取消測試，Monitor／About 和每筆請求紀錄顯示 CPU/GPU 分工。

預設 `start_layerferry.bat` 為 GPU-only；CPU profile 使用 `start_layerferry_cpu.bat`。原生運算採專案內建置的 C ABI DLL／ctypes，來源和建置校驗固定，GPU-only 不要求 DLL。完整交付證據與已測速度／品質見 [CPU-STATUS.md](CPU-STATUS.md) 及 [CPU 測試報告](CPU-REPORT.md)。

本機兩顆 Xeon E5-2697 v4，共36核心／72邏輯處理器，Windows groups為64＋8；native workers 本次均在group0。system placement 尚未證明GPU／權重NUMA locality；不把workers比較稱為雙socket最佳化。`runtime.cpu_threads` 控制Torch intra-op，`cpu_backend.native_threads` 控制原生expert pool。自動成本排程和完整NUMA placement保留後續範圍，現版僅接受固定政策。

# 2. 系統架構

```mermaid
flowchart TD
    Client[CLI / Web Chat / OpenAI 相容 API] --> Queue[有界請求佇列]
    Queue --> Runner[推理執行器：Prefill / Decode]
    Runner --> Adapter[OLMoE / Qwen3 MoE 模型適配器]
    Adapter --> Resident[GPU 常駐：Embedding / Attention / Router / LM Head]
    Resident --> Routes[每層路由結果：專家 ID / 權重 / token 分組]
    Routes --> Dispatcher[專家調度器]
    Dispatcher --> Cache[GPU 專家快取]
    Store[RAM 完整量化專家 blocks] --> Transfer[有界 pinned 暫存 / H2D 搬移]
    Transfer --> Cache
    Cache --> Dequant[有界 GPU 反量化工作區]
    Dequant --> Executor[FP16 專家計算與加權合併]
    Executor --> Adapter
    Runner --> KV[請求獨立的 GPU KV Cache]
    Runner --> Metrics[Prefill / Decode / 快取命中 / 搬移量]
    WebInfo[Web Monitor / About] --> StatusAPI[自有狀態與硬體 API]
    StatusAPI --> Metrics
```

圖中的常駐 GPU 權重只涵蓋非專家部分；全部專家仍保有一份 RAM 來源。Prefill 與 Decode 使用相同模型運算，但採不同專家排程方式。KV 快取是對話狀態，專家快取是模型權重，兩者分開管理。

## 2.1 模組與責任

| 模組 | 責任 | 不持有的權限 |
| --- | --- | --- |
| `models/adapters/` | Registry、GGUF schema、tokenizer / template policy、模型工廠與能力 | 不自行決定淘汰策略 |
| `models/olmoe.py`、`models/qwen3_moe.py` | 架構專屬 attention、router、forward 與 state 建立 | 不處理 HTTP 或快取淘汰 |
| `models/common.py`、`runtime/expert_merge.py` | 共用 RoPE / RMSNorm / KV 及依路由權重合併 | 不自行重新正規化路由權重 |
| `weights/gguf_loader.py` | GGUF metadata、tensor types、專家切片與來源 manifest | 不把讀檔能力當作 kernel 支援 |
| `weights/store.py` | CPU packed 專家權重與索引，來源權重不可變 | 不執行 GPU 計算 |
| `backends/torch_quant.py` | 支援類型的 GPU 反量化、FP16 工作區與矩陣運算 | 不決定快取淘汰策略 |
| `memory/planner.py` | 啟動與請求前的 RAM／VRAM 容量檢查 | 不自動停止其他程式 |
| `memory/expert_cache.py` | 預先配置的 GPU slot、各層配額、存活租約與淘汰 | 不修改模型的 top-k |
| `runtime/transfer.py` | CPU 暫存池、copy stream、完成事件 | 不假設下一層專家已知 |
| `runtime/executor.py` | 專家矩陣運算、token 分組與輸出合併 | 不偷偷省略專家 |
| `runtime/runner.py` | Prefill／Decode、每請求 KV、停止與取消 | 不處理 HTTP 相容細節 |
| `serving/api.py` | 後續請求驗證、SSE、佇列與 API 錯誤 | 不直接操作 CUDA slot |
| `observability/metrics.py` | CPU／GPU 時間、搬移位元組與容量報告 | 不把快取命中率當成推理速度 |

依賴方向：CLI／API → Runner → 模型適配器與執行器 → 快取、搬移及權重儲存。底層模組不匯入 HTTP 伺服器；模型差異留在適配器與運算後端。

## 2.2 記憶體配置

| 位置 | 存放內容 | 生命週期 |
| --- | --- | --- |
| 一般 RAM | 完整專家的量化 blocks、索引及 tokenizer／metadata | 模型載入至卸載 |
| 有界 pinned RAM | 少量 packed 搬移暫存，初始候選上限 64 MiB | 啟動配置、事件完成後重用 |
| GPU 固定區 | FP16／FP32 非專家權重、packed 快取 slots、搬移 scratch | 模型載入至卸載 |
| GPU 請求區 | KV、hidden states、有界 FP16 反量化與 attention／expert 工作區 | 配置依 MemoryPlan，內容依請求更新 |
| SSD | 原始 GGUF、來源資訊、可選配套與報告 | 載入來源與持久檔案 |

不把整份模型 pin 在 RAM。讀檔可使用 memmap，但 memmap 不是「全部專家已在 RAM」的證明；第一版為專家建立自有的不可變 RAM buffer，完成載入後不以 SSD 按需讀取作生成路徑。載入峰值包含映射頁面及複製暫存；RAM 不足就回報容量錯誤。

GPU 預算需同時容納：非專家權重 + packed 專家快取 + packed 搬移 scratch + 有界 FP16 反量化工作區 + KV + Prefill 工作區 + 框架與安全餘量。每個 slot 依實際 tensor types、block sizes、alignment 和 padding 計算位元組；不能用「Q4」推斷所有權重固定 0.5 byte／參數，也不能漏算反量化暫存。

# 3. 功能規格

## 3.1 模型載入與記憶體配置

### 3.1.1 功能描述

讀取指定 OLMoE 或 Qwen3 MoE GGUF，建立 RAM 量化專家來源、GPU 常駐非專家權重、有界 packed 快取與反量化工作區，並輸出容量計畫。

### 3.1.2 功能用法

先執行容量檢查，再依序載入權重；報告包含模型 revision、tensor shape／dtype、RAM／VRAM 預估與實際配置。

### 3.1.3 介面／元件命名規範

全系統以 `ModelIdentity` 表示 GGUF 來源、檔案指紋、revision 及 manifest 識別；`ExpertKey` 包含模型識別、layer ID、expert ID、各 tensor 量化類型和 layout。程式名稱採 snake_case，容量設定統一明確標示 MiB／GiB。

### 3.1.4 業務規則與限制

全系統不得因快取不足修改路由、裁剪模型專家或降低 context 後不告知。未知模型、tensor layout、未支援量化類型、容量不足及反量化後非有限權重應明確失敗。讀到 GGUF 不代表具備對應的量化運算支援。Q4_K_M 是混合量化配方，必須檢查每個 tensor，不能全部當作 Q4_K。

## 3.2 專家快取、搬移與計算

### 3.2.1 功能描述

模型路由選出專家後，透過 GPU 快取或 RAM 搬移取得完整權重，執行原始專家計算及加權合併。

### 3.2.2 功能用法

提供同步搬移參考模式、零持久快取模式及快取模式。使用固定輸入比較結果；再逐步加入 copy stream 的重疊執行。

### 3.2.3 介面／元件命名規範

沿用 3.1.3；`ExpertLease` 表示計算期間受保護的 slot，`TransferTicket` 表示搬移完成事件。快取 miss 與尚在搬移的 pending 狀態不得混為 hit。

### 3.2.4 業務規則與限制

沿用 3.1.4；尚未搬完或仍被 kernel 使用的 slot 不可覆寫。快取容量小於本次選中專家的總大小時，需分組執行全部專家，不能捨棄其中一部分。

## 3.3 請求執行與效能報告

### 3.3.1 功能描述

執行有界 Prefill 和逐 token Decode，管理 KV，輸出能解釋瓶頸的效能紀錄；後續透過 API 接入 LiteLLM。

### 3.3.2 功能用法

先以 CLI 固定 token 輸入完成驗證與 benchmark，再加入單請求 API。不同請求使用獨立 KV；模型權重快取可跨請求保留。

### 3.3.3 介面／元件命名規範

沿用 3.1.3；每次請求使用 `request_id`，測試使用 `run_id`。Prefill、Decode、排隊等待和模型載入時間分開記錄。

### 3.3.4 業務規則與限制

沿用 3.1.4；第一版 GPU 同時只執行一個請求，額外請求排隊，不能宣稱具有 continuous batching。初始 context 預設 2048、上限不超過模型原生 4096，輸入與輸出合計不得越界。MTP、DFlash、KV 量化、跨請求 prefix cache 和多 GPU 均另設里程碑。

## 3.4 網頁與 OpenAI 相容 API

### 3.4.1 功能描述

提供 Chat、Monitor、About 三個頁面；功能參考本機 Strata，視覺風格由 LayerFerry 自行設計。網頁和外部 OpenAI 相容客戶端共用同一個推理後端。

### 3.4.2 功能用法

使用者從 Chat 送出文字、設定 sampling 並停止生成；Monitor 查看真實狀態與效能；About 查看模型、引擎、硬體、能力與 API 接入資訊。外部客戶端使用 `/v1/models` 和 `/v1/chat/completions`。

### 3.4.3 介面／元件命名規範

沿用 3.1.3。網頁頁面命名為 `ChatPage`、`MonitorPage`、`AboutPage`；OpenAI 相容端點使用 `/v1/`，LayerFerry 自有監控／能力端點使用 `/api/`。

### 3.4.4 業務規則與限制

沿用 3.1.4。Chat 和外部 API 共用有界佇列，初期同時執行一個請求。UI 依模型能力顯示思考、工具與圖片控制；OLMoE 初期不宣告這些能力。未提供的硬體指標顯示 N/A，不能使用假數據。網頁是正式交付範圍，詳見 [網頁與 API 契約](WEB-API.md)。

# 4. 技術詳細設計

## 4.1 模型載入與記憶體配置技術實作

### 4.1.1 資料庫設計

不使用資料庫。每個基礎模型使用 `models/<基礎模型發布者>/<模型名稱>/`，下載的 GGUF 放 `quantized/<量化發布者>/<量化標籤>/`；來源 manifest／專家索引放 `prepared/`。`checkpoint/` 保留給可選原始權重，不是第一版必要輸入。設定採 YAML，量測報告採 JSON。

manifest 記錄基礎 model ID、GGUF repo／revision、檔案大小／SHA256、GGUF version／architecture、tokenizer／chat template 來源，以及每個 tensor 的名稱、GGML shape、量化類型、block／byte sizes、offset、專家切片和轉換 layout 版本。來源聲稱的 hash 與本機驗證結果分開保存。

### 4.1.2 程式處理邏輯

1. 使用鎖定版本的 `gguf.GGUFReader` 讀取檔案，驗證 magic、version／endian、檔案長度、offset／alignment 與 tensor bounds。目前接受 v3 little-endian，依 `general.architecture` 選擇已註冊的 `olmoe` / `qwen3moe` schema；設定指定的 adapter 必須一致。
2. 掃描所有 tensor types，再和後端支援表比對。初始目標涵蓋 `F32`、`F16`、`Q4_K`、`Q6_K`；下載後仍須證明候選檔案的所有類型及必要 metadata 均被支援。其他類型明確拒絕，不重標或默默重新量化。
3. 依 OLMoE 的實際 tensor 名稱、shape 和 GGML 維度順序建立 gate／up／down 專家索引。原生引擎以三維專家 tensor 存放各投影；切片須驗證專家軸、row block boundaries 和 byte stride，不能假設 Torch shape 或直接按參數數量除四。[OLMoE 原生模型實作](https://github.com/ggml-org/llama.cpp/blob/master/src/models/olmoe.cpp)
4. 將專家 packed bytes 複製至自有不可變 RAM buffer；不把全部專家反量化成 FP16。非專家權重可逐 tensor 用已驗證反量化轉成 GPU FP16／FP32。載入時量測峰值 RAM，避免重複保留整份 dense state_dict。
5. tokenizer 必須和 GGUF 的 token IDs、special tokens 及 chat prompt 一致；chat template 若缺失，使用經對照驗證且鎖定來源的 sidecar。不能只因模型卡列了 prompt 就聲稱配套已驗證。
6. 以實際權重大小規劃每層 packed cache slots、搬移 scratch、FP16 反量化工作區、pinned 暫存和 KV／Prefill 預算，啟動前確認可用 GPU 記憶體。
7. 引擎卸載時等待所有事件完成，再釋放 RAM、slots 與工作區。

官方 `gguf.quants.dequantize` 的 NumPy 結果作 block 級 FP32 參考，不在每個 token 上以 CPU 反量化全部模型。初期 GPU 後端以 PyTorch bitwise／reshape／scale 運算實作支援類型，通過參考對照後才用於真實 expert；融合 CUDA quantized matmul 另立優化門檻。[官方反量化原始碼](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/quants.py)

不把 `device_map="auto"` 當作專家快取引擎，也不在生成迴圈對整個 expert module 反覆 `.to()`。初期 GGUF 容器、量化運算後端與模型適配器有各自明確的支援範圍。

### 4.1.3 API 規格

內部介面草案：`load_model(config) -> RuntimeModel`、`inspect_gguf(path) -> ModelManifest`、`plan_memory(model_manifest, config) -> MemoryPlan`、`ExpertStore.view(key) -> PackedExpertView`。PackedExpertView 包含各投影的 bytes、type、shape、stride／block metadata；不將 packed uint8 假冒 dense FP16 tensor。本功能不提供單獨的 HTTP 模型載入 endpoint。

## 4.2 專家快取、搬移與計算技術實作

### 4.2.1 資料庫設計

快取索引僅在記憶體中，包含 ExpertKey、slot ID、狀態、存活租約、最後使用序號、搬移與計算完成事件。沒有持久資料庫。

### 4.2.2 程式處理邏輯

**Decode 流程：**

1. GPU 執行該層 attention 與 router，取得這一層實際 top-k 及權重。OLMoE checkpoint 的 `norm_topk_prob=false`；Qwen3 MoE adapter 則將 top-k 機率正規化。Dispatcher 僅使用模型提供的權重，不自行修改。
2. 取得該層量化專家的快取租約；resident 命中可直接取得 packed bytes，pending 則等待已有搬移。
3. miss 從 CPU 的 packed bytes 複製到 pinned 暫存，再搬到預先配置的 GPU packed slot。最初使用同步路徑驗證，之後啟用專用 copy stream。
4. 計算 stream 等待 ready event，在有界 GPU 工作區反量化本次專家的投影成 FP16，執行 gate/up/down 與 activation，按原 token 位置及路由權重合併。每次只展開正在計算的一個專家或受限小組，工作區重用須等待計算完成。
5. 登記 compute-done event；Python 函式返回不代表 GPU 已完成，必須等事件確認後才允許覆寫 slot 或重用來源暫存。
6. 執行下一層。下一層路由依賴目前 hidden state，無法保證提前知道；第一版僅嘗試同層專家間的搬移／計算重疊。

第一版使用各層固定快取配額與層內 LRU，避免單一全域 LRU 在逐層循環下把其他層的熱專家全部擠出。零快取模式保留一個必要的計算 scratch，不保留跨呼叫權重。空間不足以同時容納 top-k 時，以有界小組或逐專家計算。

packed cache 命中只省去 RAM→GPU 的專家傳輸；初期每次計算仍需 GPU 反量化，不能把命中率當作消除了反量化。FP16 工作區不跨層無限累積，decode 與 Prefill 均遵守同一上限。

先固定 expert 合併順序和參考實作一致，通過數值對照後才調整批次化。Python 管理策略，矩陣計算仍由 GPU 算子完成。路由 ID 讀回 CPU 可能產生同步成本，需獨立量測；之後才評估原生 dispatcher。

**Prefill 流程：**

每個 chunk 有很多 token，選中專家的聯集可能涵蓋整層全部專家；不能把 Decode 的 top-k 當作 Prefill 所需容量。先按 expert 分組 token，再分批搬移並計算。Decode 快取中已有的專家可以命中，但只在 Prefill 出現一次的 miss 使用暫存 slot，不自動淘汰所有 Decode 熱專家。chunk 初始為 256 tokens，後續實測 128／256／512／1024。

預測式 prefetch、LFU／混合淘汰、各層自適應配額、grouped GEMM 及 CUDA Graphs 均需以 profiler 和對照測試決定。Python 串流及 pinned memory 可以建立非同步搬移，但不保證能完全隱藏 PCIe 成本。[PyTorch CUDA 同步與 pinned memory 說明](https://docs.pytorch.org/docs/2.14/notes/cuda.html)

### 4.2.3 API 規格

內部介面草案：`cache.acquire(key) -> ExpertLease`、`transfer.submit(source, slot) -> TransferTicket`、`executor.run(routes, hidden_states) -> hidden_states`、`lease.release_after(event)`。生命週期由 Runner 統一管理，呼叫者不直接取代 slot 的底層 tensor。

## 4.3 請求執行與效能報告技術實作

### 4.3.1 資料庫設計

無資料庫。每次 benchmark 寫入 `reports/<run_id>.json`，保存設定、環境、有效參數、數值誤差、Prefill／Decode 指標及 peak RAM／VRAM。

### 4.3.2 程式處理邏輯

Runner 完成 tokenize、容量檢查、分塊 Prefill、逐 token Decode、sampling 與停止判斷。KV 沿用已驗證的模型 attention／cache 實作，先保存在 GPU；不在第一版自行重寫 attention kernel。

取消請求後停止派發新 token，等待已提交 GPU 工作安全完成，再清理該請求 KV；模型快取可以保留。錯誤請求不得讓下一個請求繼承其 KV。API 佇列初始建議深度 4，使用一個推理 worker，避免多個 Python worker 各載入一份模型。

量測至少包含：TTFT、排隊時間、Prefill tokens/s、Decode tokens/s、每層快取 hit/miss、CPU staging 時間、packed H2D bytes、實際 slot／padding bytes、傳輸事件時間、GPU 反量化時間、FP16 工作區峰值、矩陣計算時間、等待 ready event 時間、peak RAM／VRAM。以 CUDA event 量測 GPU，牆鐘量測整體請求；重疊的 copy 與 compute 時間不能直接相加當作總延遲。

### 4.3.3 API 規格

後續 API 草案：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`，支援文字 messages、model、max_tokens、temperature、top_p 與 stream。SSE 回傳標準文字 delta、finish_reason、usage，取消後不得繼續占用 KV。

初期只宣告文字生成能力，不宣告 tool calling、reasoning effort、vision 或 Responses API。LiteLLM 接入需待對應端點實測後才設定能力；不能直接沿用 Strata 的支援旗標。未知 model／參數使用明確錯誤；超過 context／記憶體可用容量回報可診斷的容量錯誤；佇列滿回報 429。

## 4.4 網頁與 OpenAI 相容 API 技術實作

### 4.4.1 資料庫設計

初期無伺服器資料庫。對話與介面偏好保存在瀏覽器 IndexedDB；請求摘要和監控樣本使用有界記憶體緩衝。模型執行設定仍由 configs 管理，瀏覽器偏好不自動改寫全域設定。

### 4.4.2 程式處理邏輯

前端採 React／TypeScript／Vite，原始碼放 `web/`；Python FastAPI 提供 OpenAI API、自有監控 API 和前端靜態檔案。前端可用獨立開發伺服器，正式執行時同源服務於預定 `http://127.0.0.1:8082/`。

Chat 使用和外部客戶端相同的 `/v1/chat/completions` 串流，將文字 delta 增量顯示。停止按鈕中止連線，後端取消該請求並安全釋放 KV。推理由單一 worker 執行，HTTP 及監控不在 GPU 執行迴圈中阻塞。

Monitor 每秒讀取快照，離開頁面後暫停高頻更新；硬體採樣獨立於推理 worker，不為了監控強制同步 GPU。About 從能力與環境快照顯示實際設定，並提供 base URL 和 model ID 的複製功能。

### 4.4.3 API 規格

OpenAI 相容文字範圍必須包含 `GET /v1/models`、`POST /v1/chat/completions` 的非串流與 SSE 串流、usage、finish_reason 和標準 error envelope。自有端點包含 `GET /api/status`、`GET /api/metrics`、`GET /api/requests`、`GET /api/about`。詳細欄位、範例與相容性完成門檻見 [WEB-API.md](WEB-API.md)。

# 5. 介面與工作流程

第一版先以 CLI 完成引擎正確性驗證，再交付 Chat、Monitor、About 網頁和 OpenAI 相容 API。Chat 與外部 API 使用相同推理佇列；Monitor 和 About 讀取自有狀態接口，完整需求見 WEB-API.md。

```mermaid
sequenceDiagram
    participant R as Runner
    participant G as GPU Router
    participant C as Expert Cache
    participant H as RAM / Transfer
    participant E as GPU Executor
    R->>G: 該層 hidden states
    G-->>R: 真實路由 ID 與權重
    R->>C: acquire 專家
    alt resident
        C-->>E: 可用的權重租約
    else miss
        C->>H: 取得 RAM 權重並提交 H2D
        H-->>C: ready event
        C-->>E: 等待 ready 後取得租約
    end
    E-->>R: 專家加權輸出
    E-->>C: compute-done event
    R->>R: 下一層 / 下一 token
```

候選設定形狀如下，只是草案，尚無可執行 CLI：

```yaml
model:
  id: allenai/OLMoE-1B-7B-0924-Instruct
  source_repo: bartowski/OLMoE-1B-7B-0924-Instruct-GGUF
  local_path: models/allenai/OLMoE-1B-7B-0924-Instruct/quantized/bartowski/Q4_K_M/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
  prepared_dir: models/allenai/OLMoE-1B-7B-0924-Instruct/prepared
  revision: REQUIRED_PINNED_GGUF_REVISION
  weight_format: gguf
  quantization_label: Q4_K_M
  adapter: olmoe
  compute_dtype: float16
runtime:
  device: cuda:0
  max_context: 2048
  prefill_chunk_tokens: 256
  active_requests: 1
expert_cache:
  storage: packed
  capacity_gib: 2
  policy: per_layer_lru
transfer:
  pinned_pool_mib: 64
  async_copy: false
```

設定為 0／0.5／1／2／4 GiB 專家快取，可分別測試反覆搬移及不同命中率。總 GPU 配置仍由 MemoryPlanner 檢查，不能把 2 GiB 專家快取誤當成整個引擎只用 2 GiB VRAM。

# 6. 環境與運維

## 6.1 目錄架構

```text
LayerFerry/
  README.md                     # 專案入口與目錄說明
  .gitignore                    # 模型、環境、日誌與產物排除規則
  docs/ARCHITECTURE.md           # 本文件
  docs/WEB-API.md                # 網頁功能與 API 契約
  docs/references/strata-20261007/ # 參考截圖與 manifest
  configs/                      # 執行與 benchmark 設定
  scripts/                      # 安裝、啟動及測試腳本
  src/layerferry/
    config.py                   # 設定驗證
    weights/types.py            # 模型／專家資料契約
    cli.py                      # CLI
    models/olmoe.py             # 模型適配器
    weights/gguf_loader.py      # GGUF 讀檔、metadata、專家索引
    weights/store.py            # RAM packed 權重來源
    backends/torch_quant.py     # GPU 反量化與 FP16 運算
    memory/planner.py           # 容量規劃
    memory/expert_cache.py      # GPU 快取
    runtime/sampling.py         # sampling 與文字 stop
    runtime/runner.py           # 推理流程
    serving/api.py              # 後續 API
    observability/metrics.py    # 指標
  web/                          # React / TypeScript / Vite
    src/pages/                  # Chat / Monitor / About
    src/components/             # 對話、採樣、指標卡片
    src/api/                    # OpenAI 與自有監控客戶端
    src/hooks/                  # 串流、監控、對話狀態
    src/styles/                 # LayerFerry 視覺樣式
    src/types/                  # API 和監控型別
    public/                     # 靜態資源
    tests/unit/                 # 前端狀態與 SSE 解析測試
    tests/e2e/                  # 三個頁面的瀏覽器測試
  tests/contracts/              # OpenAI 相容契約測試
  tests/unit/                   # 小型邏輯與狀態測試
  tests/integration/            # 真實模型／GPU／API 對照
  benchmarks/                   # benchmark 程式
  models/                       # 每模型 GGUF、可選配套、manifest
  logs/                         # 執行日誌
  reports/                      # 效能與正確性報告
```

圖中的核心引擎、API、網頁與 `pyproject.toml` 已實作。搬移／同步在 memory/expert_cache.py；專家 GPU 計算在 runtime/runner.py。真實驗證腳本放 scripts/，詳見 [IMPLEMENTATION.md](IMPLEMENTATION.md)。

根目錄 `models/` 是模型資料，`src/layerferry/models/` 是模型適配程式；兩者用途不同。`.venv/` 已在根目錄建立。模型權重、虛擬環境、日誌及報告排除於版本控制；Git repository 已初始化並保存通過測試的本機實作檢查點。

## 6.2 執行原則

使用專案獨立虛擬環境，先驗證 Torch 能識別本機 sm75 GPU 並執行 FP16 小型運算，再鎖定套件版本。另驗證支援類型的 GPU bitwise／scale 反量化。GGUF 的專家儲存保持量化，FP16 是初期計算選擇；不預設 Triton、BF16 或 FlashAttention 的特定核心可在這張卡運行。

模型與開發環境的下載位置留在專案下。起始 API 預定綁定 `127.0.0.1:8082`，啟動前檢查埠。現有 Strata 8081 和 LiteLLM 4000 不因本架構文件而變更。

## 6.3 每個模型的資料目錄

使用 `models/<基礎模型發布者>/<模型名稱>/` 建立專屬目錄。OLMoE 的 GGUF 放在 `models/allenai/OLMoE-1B-7B-0924-Instruct/quantized/bartowski/Q4_K_M/`；量化發布者和類型各自分開。基礎模型 ID 是 AllenAI，GGUF 實際來源是 bartowski，manifest 同時保存兩者。

Q4_K_M 資料夾已下載並驗證 GGUF、官方 tokenizer 和 download manifest。`checkpoint/` 保留給未來可選的官方原始權重；第一版不用先下載三個 Safetensors 分片。`prepared/` 保存檢查後的 metadata／專家索引，不預設再保存一整份 FP16 模型。具體檔名與設定見 [MODEL-STORAGE.md](MODEL-STORAGE.md)。

# 7. 測試與驗證

## 7.1 實作順序與完成門檻

| 階段 | 交付 | 完成門檻 |
| --- | --- | --- |
| A：GGUF 與量化層驗證 | 鎖定 Q4_K_M 檔案／環境；掃描全部 tensor types、索引、tokenizer；建立反量化與小型 MoE 參考 | 支援表涵蓋檔案全部類型；GPU 反量化通過 NumPy 對照；專家切片、路由與合併通過；同一 GGUF 建立固定輸入的全 GPU 參考 |
| B：同步量化 RAM offload | 專家 packed bytes 在 RAM，GPU 僅 packed scratch 和有界 FP16 工作區 | 和同一 GGUF 反量化後的同後端參考對照逐層結果／logits；生成確實觸發 packed H2D，RAM 無整份 FP16 專家副本 |
| C：GPU packed 快取 | 各層配額、LRU、租約與按 bytes 的容量檢查 | 強制 miss／淘汰／跨層同 expert ID 測試通過；slot padding 和反量化工作區受預算約束，記憶體不持續增長 |
| D：非同步搬移 | pinned pool、copy stream、ready／done events | 故意延遲 copy／compute 的測試仍正確；同步／非同步路徑對照通過 |
| E：Prefill 分組與效能報告 | chunked Prefill、每層專家分組，cache／transfer／反量化指標 | 多 chunk 與不分 chunk 的數值對照通過；冷／熱與容量矩陣可重現 |
| F：API 與網頁 | 單推理 worker、SSE、取消、有界佇列；Chat／Monitor／About | OpenAI SDK／LiteLLM 文字生成、串流、取消、錯誤與請求 KV 隔離通過；介面功能完成 |
| G：新增格式與 Flash-Next | 依 profiler 評估融合量化核心；新增其他 tensor types／Flash-Next adapter | 每個新增格式的讀檔、反量化、專家輸出與全模型均有對照；重新做容量規劃 |

MTP／DFlash 必須等支援的模型與基本執行正確後，再獨立規劃草稿模型、驗證和狀態回滾。它們不能取代專家快取的正確性測試。

## 7.2 正確性與性能分開驗證

量化正確性和 offload 正確性分開驗證。先將 GPU 的 Q4_K／Q6_K 等反量化結果和官方 NumPy FP32 參考對照；確認 scale、min、signedness、block／row layout，再統一轉 FP16。之後用同一 GGUF、同一反量化後權重、同一 attention 運算路徑，比較全 GPU、RAM offload 和 cache 模式的 router、專家輸出、逐層 hidden states 與 teacher-forced logits。

階段 A 必須固定 block 級與整模型各自的容差；初始 FP16 模型運算容差候選為 `atol=1e-3, rtol=1e-3`，不是 block 級反量化錯誤的免責門檻。超過門檻須調查 layout、同步、合併順序或運算差異，不能持續放寬。即使 logits 在容差內，接近並列的 token 也可能讓自由生成文字不同。

llama.cpp 的同一 GGUF 可作外部 token／logit 合理性對照；其融合量化核心和 LayerFerry 初期反量化＋FP16 核心可能有運算差異，不能僅憑速度不同推定 cache 政策優劣。原始 BF16／FP16 模型只作另行品質評估，量化損失不可和 cache 或讀檔錯誤混為一談。

有意義的狀態測試包括：正在搬移的來源不可重用、仍在計算的 slot 不可淘汰、同時等待同一專家不重複覆寫、容量小於 top-k 時全部專家仍執行、取消與錯誤後下一請求不受污染。

性能矩陣初始使用固定 128／512／1024 token 輸入、128 token 輸出，總長不超過 2048；另測原生上限 4096 的容量。比較同後端全 GPU、零快取、0.5／1／2／4 GiB 快取，以及同步／非同步搬移；每組分開記錄空快取與穩態快取並重複至少三次。快取政策比較可先用同一 teacher-forced token 序列，避免生成內容不同造成路由差異。

不預先承諾 tokens/s，也不把 OLMoE 的結果外推為 Flash-Next 的速度。GPU 無足夠空間做全載入基準時，先報告限制，不把不同硬體或不同精度的結果當成同條件對照。

## 7.3 Flash-Next 適配前必查項目

OLMoE adapter 能工作，不表示只換 model ID 就能載入 Flash-Next。必須確認目標 checkpoint 的 attention／狀態結構、routing 和 shared experts、PLE 等額外表、tokenizer／chat template、量化 tensor layout、專家 kernel 及 KV／MTP 所需格式。

Strata 官方文件描述 Flash-Next 的第一 shard 把專家放 RAM、非專家權重放 GPU，第二 shard 的大型 lookup table 留在 SSD；因此後續 Flash-Next 實作可能需要專屬的 SSD 表查詢路徑，不能假定所有權重都沿用 OLMoE 的 RAM 載入方案。[Strata 模型文件](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md)

# 8. 附錄與變更記錄

## 8.1 術語表

| 名稱 | 定義 |
| --- | --- |
| ModelIdentity | 用來區分 checkpoint revision 和權重布局的模型識別 |
| ExpertKey | 快取中的唯一專家識別，包含模型、層、專家及各投影的量化類型／layout |
| ExpertLease | 保護 GPU slot，直到計算事件完成的使用權 |
| TransferTicket | 追蹤一次 H2D 搬移與完成事件 |
| MemoryPlan | 常駐權重、專家快取、KV、工作區及餘量的容量計畫 |
| RAM offload | 完整量化專家保留在 CPU 記憶體，只把需要的權重放入 GPU |
| packed blocks | GGUF 中保留量化值、scales 等資訊的原始位元組 |
| dequantization | 將指定 blocks 還原成浮點權重；初期在有界 GPU 工作區執行 |

## 8.2 參考文件

- [OLMoE 官方模型卡](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct)：模型規模、授權和來源 checkpoint。
- [OLMoE checkpoint config](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/blob/main/config.json)：專家數、top-k、層數、4096 context 和 BF16。
- [Transformers OLMoE 文件](https://huggingface.co/docs/transformers/model_doc/olmoe)：模型與 KV 接口參考。
- [PyTorch CUDA 語意](https://docs.pytorch.org/docs/2.14/notes/cuda.html)：非同步操作、stream 同步、pinned memory 與 CUDA 計時。文件版本不代表本專案已安裝此版本。
- [Strata 模型文件](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md)：Flash-Next 支援範圍與分層存放方式。LayerFerry 的快取政策和開發順序是本草案的設計選擇。

- [bartowski OLMoE GGUF](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF)：量化來源、imatrix 說明、檔案與大小。
- [GGUF 格式規格](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)：metadata、tensor type、shape、alignment 與 offset。
- [官方 gguf Python 套件](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py)：reader 和 NumPy 反量化參考。
- [llama.cpp 量化配方原始碼](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp)：混合 tensor types；下載檔案仍須實際掃描，不以目前上游配方代替其歷史 metadata。

## 8.3 變更記錄

| 版本 | 日期 | 說明 |
| --- | --- | --- |
| V0.1 | 2026-10-07 | 依使用者選擇，以小型 MoE 驗證 RAM 專家來源／GPU 快取，再適配 Flash-Next；建立模組、記憶體、事件生命週期和驗證計畫。 |
| V0.2 | 2026-10-07 | 建立實際目錄骨架、README 和 Git 排除規則，補充模組用途與預定程式檔。 |
| V0.3 | 2026-10-07 | 納入 Chat／Monitor／About 網頁與 OpenAI 相容 API，保存 Strata 四張截圖，建立前端與契約測試目錄。 |
| V0.4 | 2026-10-07 | 建立 OLMoE 專屬模型資料夾，明確定義 checkpoint、prepared、quantized 和 local_path。 |
| V0.5 | 2026-10-07 | 依使用者要求改為 GGUF 優先；選 OLMoE Q4_K_M，新增 packed RAM／GPU cache、有界反量化、型別支援表與量化驗證，修訂目錄和開發順序。 |
| V0.6 | 2026-10-07 | 新增 CPU 專家計算與混合 decode 規劃入口、雙 Xeon／AVX2 硬體資料及 reference→native→overlap／auto 開發路線；現行 runtime 設定未更動。 |
| V0.7 | 2026-10-07 | 實作 CPU reference／native expert 與固定混合 decode，新增有界事件排程、故障清理與監控；記錄實際建置、啟動和測試證據，auto／NUMA 保留後續。 |
