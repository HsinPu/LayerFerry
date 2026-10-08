# LayerFerry 0.2.4

可執行的 GGUF MoE 推理引擎。完整量化專家保存在 RAM，非專家權重常駐 GPU，GPU 快取部分 packed 專家，計算時在有界工作區反量化。OLMoE／Qwen3 使用 FP16 計算，Flash-Next 實驗路徑使用 FP32。Python 管理流程，PyTorch 執行 CUDA 運算。OLMoE／Qwen3 的 CPU 混合模式可用原生 Q4_K/Q6_K 核心直接計算 RAM 專家。

已下載並驗證 OLMoE-1B-7B-0924-Instruct Q4_K_M（4.21 GB），實際載入與生成成功。模型數學、量化、快取、API 和網頁測試記錄見 [實作與測試報告](docs/IMPLEMENTATION.md)。第一版重點是驗證架構；目前 Torch 反量化尚未融合，速度仍有明顯優化空間。

新增 Qwen3-30B-A3B 官方 Q4_K_M 支援：模型專屬 adapter、per-head Q/K norm、128 維 attention head、normalized top-k、GGUF / tokenizer 驗證與容量規劃。完整檔案已驗證並成功生成英文與繁體中文；新模型測試與使用方式見 [Qwen 實作報告](docs/QWEN3-MOE-IMPLEMENTATION.md)。原 OLMoE 設定保留。

## 支援模型

以下模型與量化配方已完成完整 GGUF 載入及實際文字生成驗證。固定來源、revision、SHA256 與 tokenizer 資產記錄在 [模型目錄](configs/model-catalog/)；新增模型使用自己的 adapter 與 profile。

| 模型 | 已驗證量化與檔案大小 | Adapter | 執行模式 | 狀態與說明 |
| --- | --- | --- | --- | --- |
| OLMoE-1B-7B-0924-Instruct | bartowski Q4_K_M，4.21 GB | `olmoe` | GPU／CPU 混合 Decode | [已驗證載入與生成](docs/IMPLEMENTATION.md) |
| Qwen3-30B-A3B | Qwen 官方 Q4_K_M，18.56 GB | `qwen3moe` | GPU／CPU 混合 Decode | [已驗證英文與繁體中文生成](docs/QWEN3-MOE-IMPLEMENTATION.md) |
| Qwen3.8-Flash-Next | ISTA-DASLab GSQ＋RCO Q2_0，66.42 GB，完整兩分片 | `qwen4exp` | GPU-only，FP32 參考計算 | [實驗支援；算術與中文 OpenAI SSE 通過](docs/FLASH-NEXT.md) |

表中的 GB 為十進位檔案大小，實際 RAM／VRAM 用量另受計算精度、專家快取與 context 影響。Flash-Next 此電腦短問答的 prefill／decode 約 0.1 token/s；目前以正確性驗證為主，尚未做速度優化。

支援範圍由 GGUF architecture、tensor layout、量化型別與 tokenizer 一起決定。OLMoE／Qwen3 路徑支援 F32／F16／Q4_K／Q6_K tensors；Q4_K_M 是混合配方。Flash-Next 已驗證上述 GSQ＋RCO Q2_0 配方，專家後端接受 Q2_0／F16／F32，常駐權重與 PLE 表依配方解碼。其他模型、架構或量化配方需要另外適配與驗證；Flash-Next IQ3_S 專家目前尚未實作。

## 版本紀錄

0.2.0 新增：實際 tokenizer 的 Context 預算與送出前檢查、失敗輪次恢復、對話改名／刪除、編輯／重試／重新生成、整輪 Context 排除與 JSON 備份還原。功能與驗證見 [聊天功能交付報告](docs/CHAT-REPORT.md)。CPU／GPU 執行與速度設定保留。

0.2.1 修正：持續生成定期保存、錯誤串流保留原回答，以及 501 個以上對話／大型備份的完整還原。一般備份使用 JSON，超過 10 MiB 自動使用單一 JSONL 檔；兩種檔案都可直接匯入。修正與回歸證據見 [聊天可靠性修正報告](docs/CHAT-FIXES-0.2.1.md)。

0.2.2 修正：更完整的 SSE 首事件／順序驗證，拒絕 usage-only、錯誤角色或 choice 的回覆後仍保留原回答與後續輪次；每個對話的草稿與附件可在 Chat／Monitor／About 及切換對話時保留。送出前檢查失敗可恢復輸入，延遲附件不會跑到別的對話。草稿只保留於本次分頁，重新整理會清除。修正與證據見 [0.2.2 修正報告](docs/CHAT-FIXES-0.2.2.md)。

0.2.3 修正：後端重啟後，監控依服務識別碼重新載入請求、效能樣本及模型資訊，避免新請求被舊序號排除；短暫斷線保留紀錄，跨重啟的分頁或快照會重試。對話與草稿保留。修正與回歸證據見 [監控重啟修正報告](docs/MONITOR-FIXES-0.2.3.md)。

0.2.4 修正：監控每輪讀取最近最多 200 筆摘要，斷線或隱藏分頁恢復後能補齊中間紀錄並淘汰過期資料。第二頁讀取失敗時保留上一份完整列表，成功重試後才替換；跨重啟的識別檢查保留。修正與證據見 [監控恢復修正報告](docs/MONITOR-FIXES-0.2.4.md)。

0.2.4 後續修正：服務重啟後，Chat 依服務識別與模型設定重新計算未修改草稿的 Context 預算；延遲回來的舊結果或錯誤不會覆蓋新預算。修正與回歸證據見 [聊天預算修正報告](docs/CHAT-BUDGET-FIXES.md)。

## 啟動

在此電腦雙擊根目錄 **start_layerferry.bat**。約 34 秒載入完成後，開啟 <http://127.0.0.1:8082/>；頁面包含 Chat、Monitor、About。終端按 Ctrl+C 停止並釋放 GPU。

Qwen 使用 **start_qwen3_moe.bat**；CPU 混合 profile 使用 **start_qwen3_moe_cpu.bat**。兩者同樣使用 8082，擇一啟動。Qwen 預設 context 2048、packed 專家快取 2 GiB、非思考模式。此電腦完整載入約 2–3 分鐘，啟動終端顯示 Model ready 後再開網頁；按 Ctrl+C 卸載。新環境先完成一般 setup，再執行以下固定模型下載：

```powershell
.\.venv\Scripts\python.exe scripts\download_model.py --model qwen3-30b-a3b-q4km
```

新環境先安裝 Python 3.12、Node.js 和支援 CUDA 12.4 的 NVIDIA 驅動，再執行 **setup_layerferry.bat**。腳本使用專案內 `.venv`、鎖定依賴、驗證 CUDA、下載固定 revision 模型並建置網頁。自動瀏覽器測試另外需要已安裝 Chrome（或以 LAYERFERRY_BROWSER_CHANNEL 指定已安裝的 Playwright browser）。

```powershell
# CLI 生成；在專案根目錄執行
.\.venv\Scripts\python.exe -m layerferry infer --prompt "What is 2 + 2?" --max-tokens 16
# 真實 GGUF：零快取／快取／非同步分塊生成一致性
.\.venv\Scripts\python.exe scripts/validate_model.py
# 所有單元／契約及網頁檢查
.\test_layerferry.bat
```

設定在 `configs/default.yaml`。預設 context 2048、原生上限 4096、packed GPU 專家快取 2 GiB、prefill chunk 128、同步傳輸；sampling 0.6／0.95／20，輸出上限 256。一次運行一個 GPU 請求，最多四個等待請求；沒有跨請求 prefix cache。

## CPU 混合模式

此電腦可雙擊 **start_layerferry_cpu.bat** 啟動原生 CPU profile；Chat／API 與 GPU-only 使用方式相同，Monitor／About 顯示分工及實際 backend。設定在 `configs/hybrid-native.yaml`。GPU-only 的啟動檔與預設設定保留。

新環境先執行一般 setup，再建置 optional native CPU backend：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_cpu_backend.ps1 -InstallCompiler
```

Compiler 僅安裝在專案內；服務啟動時不編譯。建置細節見 [native CPU 說明](native/cpu/README.md)，速度、品質、容量與後續限制見 [CPU 測試報告](docs/CPU-REPORT.md)。CPU 混合支援 OLMoE 與 Qwen3 MoE 的 B1 Decode；Prefill 維持 GPU，auto／NUMA placement 尚未啟用。Qwen 原生 profile 在 `configs/qwen3-moe-hybrid.yaml`，使用 8 個 native threads、將半數未命中專家組交給 CPU，overlap 預設關閉；效能及數值結果以各模型的實測報告為準。

## API

OLMoE／Qwen3 profile 的 OpenAI base URL 為 `http://127.0.0.1:8082/v1`，model 分別為 `layerferry-olmoe`／`layerferry-qwen3-30b-a3b`。Flash-Next profile 使用 `http://127.0.0.1:8083/v1`，model 為 `layerferry-qwen38-flash-next-q2`。可讀取 `/v1/models` 確認服務中的模型。僅綁定本機，客戶端 API key 可填任意佔位文字。

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8082/v1", api_key="local")
reply = client.chat.completions.create(
    model="layerferry-olmoe",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    temperature=0, max_tokens=16,
)
print(reply.choices[0].message.content)
```

支援文字 Chat Completions、SSE、usage、stop、seed、temperature／top-p／top-k 和取消。工具、思考、圖片、Responses、MTP、DFlash、多 GPU 尚未實作。模型與量化支援範圍見上方支援模型表。Qwen3／Flash-Next profile 使用非思考 chat template；不接受 `reasoning_effort`。

## Flash-Next 實驗設定

[start_qwen38_flash_next.bat](start_qwen38_flash_next.bat) 使用 [qwen38-flash-next-gpu.yaml](configs/qwen38-flash-next-gpu.yaml)：512 context、0.5 GiB GPU 專家快取與 FP32 參考計算，網址 `http://127.0.0.1:8083`。路由專家以 Q2_0 packed bytes 放 RAM，28.8 GB PLE N-gram 表按需讀列。實際載入、短算術及中文串流 API 已驗證通過。CPU hybrid、MTP、DFlash、圖片未啟用。模型 metadata 原生 context 為 262144，LayerFerry 目前 runtime 上限為 4096；此 profile 設定 512，長 context 尚未實測。詳細使用與限制見 [Flash-Next 說明](docs/FLASH-NEXT.md)。

下載：`.venv\Scripts\python.exe scripts\download_model.py --model qwen38-flash-next-gsq-q2`。

## 目錄

| 位置 | 內容 |
| --- | --- |
| `src/layerferry/models` | Adapter registry、OLMoE／Qwen3 MoE、Flash-Next GDN／QSA／PLE 與模型 state |
| `src/layerferry/weights` | GGUF 單檔／完整分片、RAM packed 專家、按需 PLE 查表、來源與 tokenizer 驗證 |
| `src/layerferry/backends`、`native/cpu` | Torch GPU 反量化、有界 FP32 CPU reference、原生量化 CPU expert |
| `src/layerferry/memory` | 容量計畫、GPU 專家快取、租約及 CUDA events |
| `src/layerferry/runtime` | chunked prefill、KV、逐 token 生成、停止與取消 |
| `src/layerferry/serving` | FastAPI、OpenAI 相容文字 API、有界單 worker 佇列 |
| `src/layerferry/observability` | NVML／psutil 硬體與請求指標 |
| `web` | React／TypeScript Chat、Monitor、About |
| `models/<發布者>/<模型名稱>` | OLMoE、Qwen3、Flash-Next 各自的 GGUF、tokenizer、來源 manifest、prepared 索引 |
| `scripts`、`tests` | 安裝、下載、實際驗證與回歸測試 |
| `reports` | 本機 JSON 結果與截圖；不加入 Git |
| `docs` | 架構、模型目錄與 API 規格 |

完整規格：[架構](docs/ARCHITECTURE.md)、[模型儲存](docs/MODEL-STORAGE.md)、[網頁與 API](docs/WEB-API.md)。規格中的後續功能以實作報告的狀態為準。

CPU 已交付範圍見 [混合規格](docs/CPU-HYBRID.md) 和 [實作狀態](docs/CPU-STATUS.md)；auto 成本模型與完整 NUMA 調校保留後續。
