# LayerFerry 專案指示

適用於整個 repository。目前功能以程式、profile 和實測結果為準；設計文件中的後續規劃不等於已實作。

## 專案與架構

- Python 3.12、PyTorch CUDA、FastAPI；網頁為 React／TypeScript，包含 Chat、Monitor、About。依賴與版本以 `pyproject.toml`、鎖檔和 `web/package.json` 為準。
- LayerFerry 執行自己的模型 forward 和專家計算。Python 管理模型、路由、快取與 API；optional native CPU backend 負責量化 expert 計算。
- 完整 routed experts 保存在自有、不可變的 packed RAM buffer；GPU 快取部分 packed experts，使用有界反量化工作區。不得把整份專家展開成 FP16／FP32 常駐 RAM 或 GPU。
- GPU 非專家權重與工作區 dtype 依 model profile 決定，不能硬寫成 FP16。Flash-Next 的 PLE 表使用獨立唯讀 mapping、按需解碼列，不能展開整張表。
- 快取槽使用租約和 CUDA events 管理生命週期；取消、錯誤與卸載須等待未完成計算、回收工作區及關閉 mapping，避免覆寫仍在使用的專家。
- 每個請求獨立持有 KV／recurrent state，結束、取消和失敗後清理。目前一個 active GPU 請求配有界等待佇列，尚未實作跨請求 prefix cache。

## 支援模型

| 模型 | Adapter | 已驗證權重 | 計算與執行 |
| --- | --- | --- | --- |
| OLMoE-1B-7B-0924-Instruct | `olmoe` | bartowski Q4_K_M | FP16；GPU 或 CPU 混合 Decode |
| Qwen3-30B-A3B | `qwen3moe` | Qwen 官方 Q4_K_M | FP16；GPU 或 CPU 混合 Decode |
| Qwen3.8-Flash-Next | `qwen4exp` | ISTA-DASLab GSQ＋RCO Q2_0，完整兩分片 | FP32 參考實作；GPU-only，實驗支援 |

- OLMoE／Qwen3 支援 F32／F16／Q4_K／Q6_K tensors。Flash-Next routed experts 後端接受 Q2_0／F16／F32；實際完整模型僅驗證上述 Q2_0 配方，IQ3_S expert 尚未實作。
- Flash-Next 已實作 Gated Residual、GDN、gated QSA／indexer、PLE n-gram 與 shared expert。量化檔仍是混合配方；FP32 指運算精度。
- Flash-Next profile 目前 context 512、GPU cache 0.5 GiB；runtime 上限 4096。原模型 metadata 的 262144 context 不代表已支援或驗證 256K。短算術與中文 SSE 通過，只能作為初步正確性證據。
- CPU 混合目前針對 OLMoE／Qwen3 的 B1 Decode；Prefill 使用 GPU。Flash-Next CPU Q2_0 hybrid 尚未實作。
- OpenAI 文字 Chat Completions、SSE、usage、sampling 與取消可用。Tool calling、思考控制／reasoning_effort、圖片、Responses、MTP、DFlash、多 GPU 尚未實作。
- 新增模型須實作／驗證 adapter geometry、forward、實際量化後端、tokenizer、容量計畫、profile 及 catalog。同步更新 README 支援表。僅能讀 metadata、改 architecture 標籤或接上第三方推理服務，不算模型推理支援。

## 程式與資料位置

| 位置 | 責任 |
| --- | --- |
| `src/layerferry/models/` | Adapter registry、模型數學、路由及模型 state |
| `src/layerferry/weights/` | 完整 GGUF／分片驗證、packed RAM、PLE mapping、tokenizer 驗證 |
| `src/layerferry/backends/`、`native/cpu/` | GPU 反量化及 optional CPU 計算核心 |
| `src/layerferry/memory/`、`src/layerferry/runtime/` | 容量、快取、傳輸、CPU／GPU 分工、生成與清理 |
| `src/layerferry/serving/`、`src/layerferry/observability/` | API、佇列、請求與硬體指標 |
| `web/` | Chat、Monitor、About 與前端測試 |
| `configs/model-catalog/` | 可提交的固定來源、revision、SHA256 與 tokenizer catalog |
| `models/<發布者>/<模型名稱>/` | 本機權重、tokenizer、來源 receipt 與 prepared 索引；忽略於 Git |
| `reports/` | 本機測試／效能／下載收據；忽略於 Git |

模型來源、全部分片、大小、hash、tensor layout 與 tokenizer 必須一致。GGUF 副檔名不代表相容。不同模型不得共用錯誤的 tokenizer、prepared 索引或 cache slots。

## 命令與驗證

在專案根目錄使用專案內 `.venv`。新環境 setup 見 [README](README.md)；native CPU 建置見 [native/cpu/README.md](native/cpu/README.md)。

```powershell
# Python 單元與契約測試
.venv/Scripts/python.exe -m pytest -q --tb=short
# 按修改範圍先執行對應測試
.venv/Scripts/python.exe -m pytest -q tests/unit/test_flash_ops.py tests/unit/test_flash_weights.py
# OLMoE 實際模型一致性驗證
.venv/Scripts/python.exe scripts/validate_model.py
# Flash-Next 真實載入、OpenAI HTTP／SSE；完成後自動卸載
.venv/Scripts/python.exe scripts/validate_flash_model.py
# 單獨重測中文；JSON 記錄 cases_selected
.venv/Scripts/python.exe scripts/validate_flash_model.py --case greeting
# 完整 Python／前端／build／瀏覽器檢查
./test_layerferry.bat
# 文件及 patch 格式
git diff --check
```

- 改模型／量化／快取時，驗證數學或 byte oracle、小型完整模型、chunk 狀態一致性及取消／清理；支援新模型須實際載入完整權重並生成。
- 前端改動在 `web/` 執行 `npm.cmd test -- --run`、`npm.cmd run build` 與受影響的 UI 檢查；瀏覽器測試需要 Chrome 或 README 中指定的 browser channel。
- 只改文件時核對模型、profile、命令、相對連結與 `git diff --check`，不需重新下載或載入大型模型。驗證通過後，只有新修改、失敗或未解疑慮才重跑。
- 區分設定 context、實際 token 數和已測長度；效能記錄 model hash、dtype、cache、sampling、prefill／decode 與 RAM／VRAM。分開列出載入時間、未完成案例與已通過案例。
- Windows 工具輸出使用 UTF-8，避免中文／emoji 被 CP950 中斷。推理成功與測試腳本／輸出錯誤須分開判定。

## 手動啟動

- OLMoE：`start_layerferry.bat`／`start_layerferry_cpu.bat`。
- Qwen3：`start_qwen3_moe.bat`／`start_qwen3_moe_cpu.bat`。
- 前兩者使用 8082，擇一啟動。模型 ID 與 profile 詳見 README。
- Flash-Next：`start_qwen38_flash_next.bat`，使用 `configs/qwen38-flash-next-gpu.yaml`、8083，model ID `layerferry-qwen38-flash-next-q2`。
- `Model ready` 後再發請求；Ctrl+C 停止與卸載。保留使用者正在運行的其他服務，先確認埠與容量。

## Git 與來源

- 可提交：程式、測試、小型固定 oracle fixtures、model catalog、通用 profile、README 與文件。
- 排除：模型／tokenizer／prepared、reports、logs、backups、.venv、web/node_modules、web/dist、native 編譯產物、資料庫、壓縮下載、.env、金鑰與憑證。以 `.gitignore` 為準，不用 force-add 繞過。
- 提交前檢查 `git status`、`git diff --cached` 與檔案範圍，採用現有英文 Conventional Commit 格式。執行使用者授權的 Git 操作；commit 不代表已授權 push。
- 保留第三方來源與授權；Flash-Next 獨立 oracle 的 Strata MIT notice 位於 `docs/notices/`，LayerFerry 不依賴 Strata runtime binaries。

## CodeGraph

若 CodeGraph MCP 可用，結構、架構及 flow 問題優先 `codegraph_explore`；symbol 定位用 `codegraph_search`，呼叫關係用 callers／callees，影響分析用 impact，單一完整定義用 node。使用回傳 source；pending sync 的檔案直接讀取核對。Literal、註解及日誌用 `rg`；工具未提供或未覆蓋細節時再直接讀檔／搜尋。若回報未初始化，提出 Windows 命令 `codegraph.cmd init -i`，不要使用可能被 execution policy 阻擋的 `.ps1` shim。

相關文件：[模型與啟動](README.md)、[模型儲存](docs/MODEL-STORAGE.md)、[Flash-Next](docs/FLASH-NEXT.md)、[CPU 狀態](docs/CPU-STATUS.md)、[網頁／API](docs/WEB-API.md)。
