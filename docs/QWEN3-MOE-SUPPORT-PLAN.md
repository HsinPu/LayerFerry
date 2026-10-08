---
title: LayerFerry Qwen3 MoE 支援規劃
version: V0.2
createdDate: '2026-10-08'
lastUpdated: '2026-10-08'
status: A–F 已完成
author: Codex
documentType: Spec
---

> 歷史記錄：本文件保存先前 OLMoE／Qwen3／CPU 的設計或交付證據。第一版目前僅支援 Qwen3.8-Flash-Next；舊模型與 CPU hybrid 未啟用。現行範圍見 [README](../README.md) 與 [第一版驗收](FLASH-NEXT-V1.md)。

# 1. 概覽

## 1.1 目標與範圍

第一個新增模型為 Qwen/Qwen3-30B-A3B 的官方 GGUF Q4_K_M。保留目前 OLMoE 功能，讓模型權重繼續放在 RAM，由 GPU 快取專家，並沿用已建立的 CPU 混合分派、Chat、Monitor、About 與 OpenAI 格式 API。

本文件保存核准的支援設計。A–F 已實作並完成真實模型、CPU、API 與網頁驗證。現況與限制見 [Qwen 實作與驗證報告](QWEN3-MOE-IMPLEMENTATION.md)。

第一輪設定：單 GPU、context 2048、GPU 專家快取 2 GiB、CPU 分派關閉、非思考模式、temperature 0。驗證後再測 context 4096 與 CPU 混合執行。這些是測試起點，並非已量測的最佳效能設定。

本輪不包含 Flash-Next、DFlash、MTP、多 GPU、YaRN 長 context、思考強度控制或 tool calling。Qwen3 MoE 支援完成後，Flash-Next 仍需自己的模型 adapter 與狀態設計。

## 1.2 已確認的相容性與限制

2026-10-08 的相容性探測已讀取官方 GGUF 的前 1 MiB，確認 architecture 為 qwen3moe；規劃當時 EngineConfig 與 GGUFModelStore 都拒絕此架構；本次已改為依 registry 與 schema 接受已註冊的 qwen3moe。OLMoE 對照 fixture 可載入，Qwen 架構負向測試使用小型合成 fixture，不是完整 Qwen 權重推理。

| 項目 | 現有 OLMoE 路徑 | Qwen3-30B-A3B 需求 |
|---|---|---|
| 架構選擇 | 固定 olmoe | qwen3moe adapter，明確驗證架構 |
| Attention head dimension | n_embd / n_heads | 明確讀取 128；2048 / 32 = 64 不適用 |
| Q / K normalization | 在投影通道上使用 OLMoE 規則 | reshape 成 head 後，逐 head RMSNorm |
| Router 權重 | 現有 OLMoE 規則 | FP32 softmax、top-8，再將選中權重正規化 |
| 專家 FFN 寬度 | 目前使用一般 FFN 欄位 | expert_feed_forward_length = 768，不能使用 6144 |
| Tokenizer 資產 | 固定要求 special_tokens_map.json | 官方 Qwen revision 沒有該檔；必需檔案由 adapter 決定 |
| KV 容量 | 使用推導的 head dimension | 使用實際 K / V head dimension，包含暫存峰值 |

GGUF 格式相同不代表計算架構相同；必須同時支援 metadata、tensor layout、tokenizer、attention 與 router 語義。

## 1.3 完成條件

- 原有 OLMoE 載入、推理、CPU 混合執行及 API / UI 回歸檢查通過。
- 官方 Qwen GGUF 完整檔案大小與 SHA256 通過，所有 tensor 與量化型別掃描完成。
- Qwen 小型數值對照及真實模型 GPU 計算路徑通過。
- 相同權重、輸入 token 與路由下，CPU / GPU 混合分派維持數值一致性。
- API 能正確呈現載入模型、context、能力與 usage；取消後下一次請求可正常執行。
- 留下設定、版本、記憶體峰值、數值差異與短推理結果。速度只能依實測報告，不預先承諾 tokens/s。

# 2. 系統架構

## 2.1 現況與耦合位置

以目前提交 5d619be2a30f34fcf2d1298d6dc2cf44e5e40e5d 為基線。

| 現有模組 | 需要拆出的模型專屬責任 |
|---|---|
| src/layerferry/runtime/runner.py | olmoe 限制、OlmoeModel 建立、KVState 與 About 中的固定 adapter |
| src/layerferry/weights/gguf_loader.py | architecture 限制、模型 metadata 與 tensor schema |
| src/layerferry/weights/types.py | Manifest 缺少明確 head dimension |
| src/layerferry/weights/tokenizer_validation.py | 固定必需檔案與模型 token 規則 |
| src/layerferry/runtime/expert_dispatcher.py | 從 models.olmoe 匯入共用 merge_expert_output |
| src/layerferry/memory/planner.py | 用 hidden / heads 估 KV，用一般 FFN 長度估專家 workspace |
| scripts/download_model.py | 固定 OLMoE 下載來源、檔名與檔案 hash |

RAM packed weights、GPU cache、CPU backend、固定路由分派、取消控制與服務層應繼續共用。模型尺寸仍從檔案讀取；需要解除的是模型計算規則與資產規則的固定綁定。

## 2.2 方案比較

| 方案 | 優點 | 成本與風險 | 決策 |
|---|---|---|---|
| 在 runner / loader 加 if / else | 最少初始改動 | 每增加模型都擴散分支，難以驗證模型責任 | 僅容許局部過渡 |
| 小型 adapter registry | 分離模型規則，沿用快取與分派核心 | 需先封裝 OLMoE，增加明確介面 | 採用 |
| 重寫通用推理框架或更換 backend | 可涵蓋更多架構 | 範圍大，無法保持第一版小步驗收 | 延後 |

## 2.3 責任邊界

```mermaid
flowchart TD
    E["Engine / CLI"] --> R["內建 Adapter Registry"]
    R --> O["OLMoE Adapter"]
    R --> Q["Qwen3 MoE Adapter"]
    O --> P["模型 schema / tokenizer / model factory"]
    Q --> P
    P --> G["共用 GGUF reader 與檔案驗證"]
    G --> W["RAM packed weights"]
    W --> C["GPU 專家快取 / CPU backend"]
    C --> D["共用 expert dispatcher"]
    D --> M["所選模型的 forward"]
    M --> S["Engine 狀態 / API / Chat / Monitor / About"]
```

Engine 選擇 adapter 並把明確 schema 傳給 reader；reader 不自行猜測模型。Registry 第一輪只登錄 olmoe、qwen3moe，不從任意路徑動態載入 plugin。

Adapter 負責架構驗證、tensor schema、模型工廠、tokenizer 資產、chat template 與能力描述。Model 負責 forward 與 create_state。Engine 負責生成迴圈、鎖、取消與資源生命週期。

GenerationState 至少提供 length、nbytes、clear。目前兩個模型可共用 GQA KV 實作；Engine 不直接依賴 keys / values 清單，避免未來 Flash-Next 的 recurrent state 被迫套用 KV 介面。

## 2.4 目標目錄

下列新檔案尚未建立。

```text
src/layerferry/
  models/
    common.py
    olmoe.py
    qwen3_moe.py
    adapters/
      base.py
      registry.py
      olmoe.py
      qwen3_moe.py
  weights/
    gguf_loader.py
    types.py
    tokenizer_validation.py
  runtime/
    runner.py
    expert_merge.py
  memory/
    planner.py
configs/
  model-catalog/
    olmoe-q4km.json
    qwen3-30b-a3b-q4km.json
  qwen3-moe-gpu.yaml
  qwen3-moe-hybrid.yaml
scripts/
  download_model.py
  validate_qwen3_reference.py
tests/unit/
  test_model_adapters.py
  test_qwen3_gguf.py
  test_qwen3_reference.py
```

共用合併函式移至 runtime/expert_merge.py，維持既有累加順序與數值語義；必要時保留舊匯入位置的相容 wrapper。每個模型只擁有自己的 architecture 與 forward，不複製 cache / dispatcher。

# 3. 功能規格

## 3.1 Adapter 選擇與相容

### 3.1.1 功能描述
讓設定檔選擇已登錄模型架構，並驗證 GGUF 與 adapter 一致。預設 OLMoE 設定維持可用。

### 3.1.2 功能用法
使用既有 --config 選擇 OLMoE 或新 Qwen profile；inspect、infer、serve 使用同一套解析流程。

### 3.1.3 介面／元件命名規範
使用 ModelAdapter、AdapterRegistry、GenerationState；architecture key 固定為 olmoe / qwen3moe。ModelAdapter 與目前模型設定欄位的對應集中在 registry。

### 3.1.4 業務規則與限制
未知架構、設定與 GGUF 不一致、schema 不完整均立即拒絕。不得以 OLMoE fallback 嘗試執行 Qwen。

## 3.2 GGUF 與模型資產

### 3.2.1 功能描述
支援固定 revision 的 Qwen GGUF、tokenizer 與下載 manifest，沿用完整性驗證及可續傳下載。

### 3.2.2 功能用法
未來下載腳本以 catalog id 選擇模型；實體資產放入 models/Qwen/Qwen3-30B-A3B/quantized/Qwen/Q4_K_M/，其中包含 GGUF、tokenizer/、download manifest 與獨立的 prepared/ 快取。

### 3.2.3 介面／元件命名規範
下載描述放在 configs/model-catalog/；模型權重維持忽略追蹤。Catalog 記錄 repo、revision、檔名、byte size、SHA256 及逐一 tokenizer 檔案 hash。

### 3.2.4 業務規則與限制
不得信任檔名中的 Q4 就視為支援所有 tensors。完整掃描前不宣告量化相容；未支援型別必須列出並拒絕載入。無需建立不存在的 special_tokens_map.json。

## 3.3 Qwen3 MoE 計算與容量

### 3.3.1 功能描述
實作 Qwen3 MoE attention、per-head Q/K RMSNorm、RoPE、router 與 expert FFN，並正確計算 KV 和 workspace。

### 3.3.2 功能用法
先用小型固定權重與 token 測數值，再用完整 Qwen GGUF 進行單 GPU 短生成；初始 context 2048，後續驗證 4096。

### 3.3.3 介面／元件命名規範
Qwen3MoeModel 使用自己的 config / schema；ModelManifest 增加明確 head_dim 與專家 FFN 語義。若支援不等長 K / V 維度，manifest 必須分別表達，不能共用錯誤推導。

### 3.3.4 業務規則與限制
norm_topk_prob 必須依模型語義實作；共用 dispatcher 不再次正規化權重。規劃的 context 不代表完整 40K 或 128K 支援，長 context 另行驗證。

## 3.4 共用分派與服務整合

### 3.4.1 功能描述
新模型沿用 GPU 專家快取、CPU reference / native backend、固定路由與 OpenAI API，顯示實際模型能力。

### 3.4.2 功能用法
GPU 計算通過後，再比較 CPU miss 分派比例 0、0.5、1；先關閉 overlap，再開啟。Chat、Monitor、About 保留原有頁面。

### 3.4.3 介面／元件命名規範
沿用現有路由設定與 metrics 命名；模型資訊由 adapter 提供。reasoning、tools 等能力必須跟已完成的服務行為一致。

### 3.4.4 業務規則與限制
GPU-only 指專家計算放在 GPU，仍可由 RAM 載入與換入專家，不代表全部權重常駐 VRAM。第一輪使用 enable_thinking=False；思考控制與工具能力旗標維持關閉。

# 4. 技術詳細設計

## 4.1 Adapter 選擇與相容

### 4.1.1 資料庫設計
無新增資料庫或資料表。Adapter registry 為程式內建映射。

### 4.1.2 程式處理邏輯
先把 OLMoE 行為封裝到 adapter，在不改變計算結果的前提下解除 runner / CLI 的直接依賴；再登錄 Qwen。建立模型前完成 schema、容量、tokenizer 驗證。狀態建立與清理由 model / GenerationState 提供，Engine 維持既有取消與鎖定規則。

### 4.1.3 API 規格
沿用目前 OpenAI 格式端點與錯誤格式；不新增任意 adapter 載入 API。模型列表與 About 使用已載入模型的 adapter 與能力資訊。

## 4.2 GGUF 與模型資產

### 4.2.1 資料庫設計
無資料庫。使用 catalog、download manifest 與本機 prepared manifest。新增 schema_version = 2；既有 layout_version 的量化 layout 意義保持不變。舊 prepared 資產可由原 GGUF 重建。

### 4.2.2 程式處理邏輯
共用 reader 保留 offset、範圍、alignment、重疊、檔案 hash 與 packed tensor 驗證。Qwen schema 定義 attention / Q-K norm / router / experts / embeddings / output 等必要 tensors，以及各自 shape；是否允許 output 權重共用依 metadata 與 adapter 規則確認。

Tokenizer 檔案以固定 revision 和 hash 驗證，維持 local_files_only 與 trust_remote_code=False。Qwen 使用 config.json、generation_config.json、merges.txt、tokenizer.json、tokenizer_config.json、vocab.json；下載清單可含生成設定，tokenizer validator 的必需集合由 adapter 決定。特殊 token ID、EOS、im_start / im_end 與 chat template 需實際驗證。

完整 GGUF 需掃描所有 tensor type、shape 與 block layout；現有 F32、F16、Q4_K、Q6_K 之外若出現型別，先停在相容性檢查並提出最小新增 kernel 需求。

### 4.2.3 API 規格
不改推理 API 的 model 選擇語義。尚未通過資產驗證的模型不得呈現為 ready；錯誤需指出 architecture、tensor 或資產名稱。

## 4.3 Qwen3 MoE 計算與容量

### 4.3.1 資料庫設計
無資料庫。ModelManifest 儲存實際 heads、KV heads、head dimension、expert width、native context、RoPE 與 norm 參數。

### 4.3.2 程式處理邏輯
已確認 metadata / 官方 config：48 層、hidden 2048、32 attention heads、4 KV heads、head dimension 128、128 experts、每 token top-8、expert width 768、RoPE base 1000000。

從官方 config 推導的 Torch 計算 shape：Q projection 4096 × 2048，K / V 512 × 2048，O projection 2048 × 4096；Q / K norm 權重長度 128；expert gate / up 為 128 × 768 × 2048，down 為 128 × 2048 × 768。這些計算 shape 已由完整 GGUF tensor table 與 sidecar 驗證；GGUF storage dimension order 由 loader 明確轉換。

Attention 在投影後 reshape 到 head dimension，再分別對 Q / K 逐 head RMSNorm、套用 RoPE 及 GQA。Router 先做 FP32 softmax、取 top-k，選中機率除以其總和，再轉計算 dtype。路由、expert 合併與不同放置方式共用相同權重。

FP16 KV 主體估算為 2 × 48 × context × 4 × 128 × 2 bytes：2048 為 192 MiB，4096 為 384 MiB。容量檢查還要計入 KV 擴展時舊 / 新張量共存、attention / logits 暫存、常駐非專家權重、packed cache / scratch、解量化 workspace、CPU / pinned buffer 與框架餘量。

使用同一 adapter 的 chat template 同時計算 token budget 與實際生成輸入，明確傳入 enable_thinking=False，避免預估與推理使用不同模板。

### 4.3.3 API 規格
以實際設定與可用狀態回報 context。prompt_tokens、completion_tokens 與 streaming usage 使用目前計數規則；不得把 GGUF 宣告的 native context 當成已開啟容量。

## 4.4 共用分派與服務整合

### 4.4.1 資料庫設計
無新增資料庫，無既有聊天資料遷移。既有前端資料結構優先保持相容。

### 4.4.2 程式處理邏輯
先保持 GPU-only 路由，完成同權重數值對照；CPU reference 驗證後才接 native backend。測試未命中專家比例 0 / 0.5 / 1，初始 CPU threads 8，overlap 關閉 / 開啟各自驗證。比例由未命中專家組計算，實際有效值需記錄，不能直接套用 OLMoE 的效能結論。

Teacher forcing 固定輸入 token，先比較 router IDs、權重及 logits，避免生成分歧掩蓋放置錯誤。取消、例外與卸載後必須釋放該次狀態，再測下一次請求。Monitor 顯示該模型的實際 cache、CPU 分派與容量；About 顯示已驗證能力。

### 4.4.3 API 規格
沿用 /v1/models、/v1/chat/completions、SSE 與既有本機監控端點。第一輪提供文字聊天與 streaming；不新增 reasoning_effort / tool calling 相容聲明，也不新增 UI 設定來宣告未實作能力。

# 5. 介面與工作流程

使用者流程：選擇新 Qwen profile → 檢查完整模型與 tokenizer → 容量 preflight → 載入 → 短推理 → 開啟現有 Chat → 查看 Monitor / About。

開發流程：封裝 OLMoE → schema / 資產驗證 → 小型 Qwen 數值對照 → 真實模型 GPU 推理 → CPU 混合驗證 → 服務與 UI 回歸。

inspect 應列出 architecture、tensor types、expert width、head dimension、宣告 context、實際配置 context 與容量估算。模型資訊取自已驗證 manifest；錯誤不應只留下「不支援 OLMoE」等固定字樣。

本機資產資料夾依模型分開，既有 OLMoE 檔案、設定與啟動方式保持可用。測試報告與權重不加入 Git；可重現的設定、測試程式與本文加入版本管理。

# 6. 環境與運維

## 6.1 容量與版本快照

2026-10-08 只讀硬體快照：RAM 約 127.9 GiB、可用約 102.3 GiB；單張 NVIDIA GeForce RTX 2080 Ti，nvidia-smi 回報 VRAM 22528 MiB（22 GiB）、可用 21511 MiB。可用量會改變，完整載入前必須重新取得。

目標 GGUF 大小 18,556,685,824 bytes，約 17.28 GiB。現有 host RAM preflight 公式估計本輪約需 35.64 GiB，但這不是實際載入峰值；adapter 的暫存與狀態容量需加入檢查。不得先把 30B 模型完整展開成 FP32 作 reference，以免消耗超出測試預算。

現有環境已包含 Transformers 4.51.3 的 Qwen3Moe 參考實作，可優先用於小模型對照。實作時記錄 Python、PyTorch、Transformers、CUDA、driver 與 engine commit，不因規劃而先升級套件。

## 6.2 分階段實作與停止條件

| 階段 | 工作與主要範圍 | 驗收 | 不通過時 |
|---|---|---|---|
| A | 封裝 OLMoE adapter、registry、state、共用 expert merge；調整 runner / CLI | 原 OLMoE 數值、生命週期、既有測試通過 | 修正封裝，不進入 Qwen |
| B | Qwen schema、manifest、catalog、tokenizer policy、KV / workspace 容量；先用小 fixture | 正負向 schema、資產與 head dimension 測試通過 | 列出缺少欄位 / 型別 |
| C | Qwen3 MoE model；小型固定權重對照 Transformers | attention、router、expert、分段 KV、logits 通過 | 定位首個分歧層 / token |
| D | 驗證完整下載與完整 tensor table；真實模型 GPU-only，cache 0 / 0.5 / 2 GiB | 短生成、同 GGUF 數值對照、記憶體峰值與 context 2048；通過後試 4096 | 保留數值或容量失敗報告 |
| E | CPU reference → native → overlap；比例 0 / 0.5 / 1 | 固定 token / 路由對照、取消與後續推理通過 | 回到 GPU-only，修正 CPU 邊界 |
| F | OpenAI API、SSE、budget / usage、Chat / Monitor / About、文件 | 服務整合與原有 UI 回歸通過 | 不宣告完整支援 |

A–F 已完成。各階段沿用以下驗收與停止條件；完整執行結果記錄在實作報告，未進行 commit 或 push。

下載腳本保留 .part 續傳與完整檔案 hash 驗證。資料失敗不得改寫已確認的 OLMoE 資產。新 profile 可停用並切回既有 OLMoE profile，作為回復方式。

# 7. 測試與驗證

## 7.1 單元與數值測試

- Registry：未知架構、設定 / 檔案不一致、OLMoE 舊設定相容。
- GGUF：錯誤 shape、head dimension、expert width、型別、範圍、缺少 tensor；unsupported architecture 必須明確失敗。
- Tokenizer：官方檔案集合、hash、特殊 token、EOS、模板一致、錯誤模型 tokenizer 拒絕；不依賴虛構的 special_tokens_map.json。
- 小型 Qwen：採用 head_dim 不等於 hidden / heads 的設定，固定權重與 token，對照 Transformers FP32。初始參考容差 rtol 1e-4、atol 1e-5；若不通過，先檢查累加與計算規則。
- Router：top-k IDs、選中權重和為 1、expert 合併順序；dispatcher 不改變 adapter 提供的權重。
- KV：完整 prompt 與分段 prompt、一 token 增長、取消清理、長度上限與容量估算。
- 每種量化沿用對應 block 對照；FP16 / native 容差以固定數據先定義並記錄，再進行放置矩陣，不為了通過結果任意放寬。

記錄 max absolute error、RMSE、top-1 / top-k logits 差異、router IDs 與首個分歧位置；不能只看輸出文字「像正常回答」。

## 7.2 真實模型與執行矩陣

固定模型檔案、tokenizer revision、同一 prompt tokens、seed 與 template；短英文與繁體中文題目各設定 max_tokens = 16，記錄實際輸出數與 EOS；temperature 0、非思考模式。

先在 GPU-only 比較 cache 容量，再固定容量測 CPU 分派比例與 overlap。context 2048 通過後試 4096；每次重新記錄可用 RAM / VRAM、載入與生成峰值、prefill / decode、cache hit / miss、CPU 工作量與取消結果。

同 GGUF oracle 可採用小範圍解量化的逐層對照，或在可用資源允許時使用 llama.cpp 同檔案獨立比對；llama.cpp 是驗證工具，不作 LayerFerry runtime backend。不要求下載整個 BF16 模型；GGUF 與原 BF16 的品質差異是另一個研究題目。

## 7.3 API 與回歸驗收

驗證模型列表、chat、SSE 結束訊號、usage、token budget、context 超限、取消及取消後下一次請求。模型未載入或資產不相容時，readiness 必須失敗；About 與 Monitor 不得殘留 OLMoE 標籤或錯誤容量。

原有後端、前端與 UI 測試皆為回歸閘門。舊測試通過不代表新模型已支援，必須另有 Qwen 的完整載入與真實推理證據。

下列新 profile 已建立，可在完整資產就緒後執行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m layerferry.cli --config configs/qwen3-moe-gpu.yaml inspect
.\.venv\Scripts\python.exe -m layerferry.cli --config configs/qwen3-moe-gpu.yaml infer --max-tokens 16 --report reports/qwen3-gpu.json
.\.venv\Scripts\python.exe -m layerferry.cli --config configs/qwen3-moe-hybrid.yaml infer --max-tokens 16 --report reports/qwen3-hybrid.json
```

# 8. 附錄與變更記錄

## 8.1 術語表

| 術語 | 本文件定義 |
|---|---|
| Adapter | 封裝模型專屬架構、資產與計算規則 |
| GPU-only | GPU 執行專家計算，仍使用 RAM packed weights 與 GPU cache |
| CPU miss 分派 | 將部分未命中 GPU cache 的專家組交給 CPU backend |
| Teacher forcing | 固定每一步輸入 token，隔離生成分歧造成的干擾 |
| 宣告 context | 模型檔案或設定宣告的長度，不等於 engine 已驗證容量 |
| Prepared manifest | 原始 GGUF 衍生的本機快取描述，可重新產生 |

## 8.2 參考文件

官方模型與固定版本來源：

- [Qwen3-30B-A3B 官方模型卡](https://huggingface.co/Qwen/Qwen3-30B-A3B)
- [官方 config，revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json)
- [官方 GGUF 倉庫](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF)
- [Q4_K_M，revision e4d4bafdfb96a411a163846265362aceb0b9c63a](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/blob/e4d4bafdfb96a411a163846265362aceb0b9c63a/Qwen3-30B-A3B-Q4_K_M.gguf)

HF 宣告的目標完整 SHA256：0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5。本次已取得完整檔案並實際計算 SHA256，與預期值一致。

官方 config 與 GGUF 宣告 40960；模型卡列出原生 32768、使用 YaRN 可到 131072。本輪不依這些宣告直接開滿，而以實際 configured context 和測試結果為準。

GGUF 前綴 metadata 含 general.finetune = gptq；不能因此推論整條量化流程或宣告等同原始 BF16 品質。本輪數值對照必須使用相同 GGUF 權重。

本機依據：

- [架構文件](C:/Users/win10/Desktop/LayerFerry/docs/ARCHITECTURE.md)
- [CPU 混合分派](C:/Users/win10/Desktop/LayerFerry/docs/CPU-HYBRID.md)
- [Web 與 API](C:/Users/win10/Desktop/LayerFerry/docs/WEB-API.md)
- [本機 Qwen 相容性探測報告](C:/Users/win10/Desktop/LayerFerry/reports/QWEN-MOE-COMPAT-20261008.md)

相容性報告與其 evidence 目前是本機忽略追蹤的檔案，遠端 checkout 不一定具有這些資產。

## 8.3 變更記錄

| 日期 | 版本 | 變更 |
|---|---|---|
| 2026-10-08 | V0.1 | 建立 Qwen3-30B-A3B Q4_K_M adapter 支援規劃 |
| 2026-10-08 | V0.2 | A–F 實作與真實 GGUF / CPU / API / 網頁驗證完成 |
