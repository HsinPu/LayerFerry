# LayerFerry 0.2.4

可執行的 GGUF MoE 推理引擎。完整量化專家保存在 RAM，非專家權重常駐 GPU，GPU 快取部分 packed 專家，計算時在有界 FP16 工作區反量化。Python 管理流程，PyTorch 執行 CUDA 運算。CPU 混合模式可用原生 Q4_K/Q6_K 核心直接計算 RAM 專家。

已下載並驗證 OLMoE-1B-7B-0924-Instruct Q4_K_M（4.21 GB），實際載入與生成成功。模型數學、量化、快取、API 和網頁測試記錄見 [實作與測試報告](docs/IMPLEMENTATION.md)。第一版重點是驗證架構；目前 Torch 反量化尚未融合，速度仍有明顯優化空間。

0.2.0 新增：實際 tokenizer 的 Context 預算與送出前檢查、失敗輪次恢復、對話改名／刪除、編輯／重試／重新生成、整輪 Context 排除與 JSON 備份還原。功能與驗證見 [聊天功能交付報告](docs/CHAT-REPORT.md)。CPU／GPU 執行與速度設定保留。

0.2.1 修正：持續生成定期保存、錯誤串流保留原回答，以及 501 個以上對話／大型備份的完整還原。一般備份使用 JSON，超過 10 MiB 自動使用單一 JSONL 檔；兩種檔案都可直接匯入。修正與回歸證據見 [聊天可靠性修正報告](docs/CHAT-FIXES-0.2.1.md)。

0.2.2 修正：更完整的 SSE 首事件／順序驗證，拒絕 usage-only、錯誤角色或 choice 的回覆後仍保留原回答與後續輪次；每個對話的草稿與附件可在 Chat／Monitor／About 及切換對話時保留。送出前檢查失敗可恢復輸入，延遲附件不會跑到別的對話。草稿只保留於本次分頁，重新整理會清除。修正與證據見 [0.2.2 修正報告](docs/CHAT-FIXES-0.2.2.md)。

0.2.3 修正：後端重啟後，監控依服務識別碼重新載入請求、效能樣本及模型資訊，避免新請求被舊序號排除；短暫斷線保留紀錄，跨重啟的分頁或快照會重試。對話與草稿保留。修正與回歸證據見 [監控重啟修正報告](docs/MONITOR-FIXES-0.2.3.md)。

0.2.4 修正：監控每輪讀取最近最多 200 筆摘要，斷線或隱藏分頁恢復後能補齊中間紀錄並淘汰過期資料。第二頁讀取失敗時保留上一份完整列表，成功重試後才替換；跨重啟的識別檢查保留。修正與證據見 [監控恢復修正報告](docs/MONITOR-FIXES-0.2.4.md)。

0.2.4 後續修正：服務重啟後，Chat 依服務識別與模型設定重新計算未修改草稿的 Context 預算；延遲回來的舊結果或錯誤不會覆蓋新預算。修正與回歸證據見 [聊天預算修正報告](docs/CHAT-BUDGET-FIXES.md)。

## 啟動

在此電腦雙擊根目錄 **start_layerferry.bat**。約 34 秒載入完成後，開啟 <http://127.0.0.1:8082/>；頁面包含 Chat、Monitor、About。終端按 Ctrl+C 停止並釋放 GPU。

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

Compiler 僅安裝在專案內；服務啟動時不編譯。建置細節見 [native CPU 說明](native/cpu/README.md)，速度、品質、容量與後續限制見 [CPU 測試報告](docs/CPU-REPORT.md)。目前 CPU 混合僅支援 OLMoE 的 B1 Decode；Prefill 維持 GPU，auto／NUMA placement 尚未啟用。

## API

OpenAI base URL：`http://127.0.0.1:8082/v1`，model：`layerferry-olmoe`。僅綁定本機，客戶端 API key 可填任意佔位文字。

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

支援文字 Chat Completions、SSE、usage、stop、seed、temperature／top-p／top-k 和取消。工具、思考、圖片、Responses、MTP、DFlash、多 GPU、Flash-Next 尚未實作。任意 GGUF 不保證可載入；目前 adapter 僅 OLMoE，支持 F32／F16／Q4_K／Q6_K tensors。

## 目錄

| 位置 | 內容 |
| --- | --- |
| `src/layerferry/models` | OLMoE 注意力、路由及專家合併 |
| `src/layerferry/weights` | GGUF 索引、完整 RAM packed 專家、來源與 tokenizer 驗證 |
| `src/layerferry/backends`、`native/cpu` | Torch GPU 反量化、有界 FP32 CPU reference、原生量化 CPU expert |
| `src/layerferry/memory` | 容量計畫、GPU 專家快取、租約及 CUDA events |
| `src/layerferry/runtime` | chunked prefill、KV、逐 token 生成、停止與取消 |
| `src/layerferry/serving` | FastAPI、OpenAI 相容文字 API、有界單 worker 佇列 |
| `src/layerferry/observability` | NVML／psutil 硬體與請求指標 |
| `web` | React／TypeScript Chat、Monitor、About |
| `models/allenai/OLMoE-1B-7B-0924-Instruct` | 模型、tokenizer、來源 manifest、prepared 索引 |
| `scripts`、`tests` | 安裝、下載、實際驗證與回歸測試 |
| `reports` | 本機 JSON 結果與截圖；不加入 Git |
| `docs` | 架構、模型目錄與 API 規格 |

完整規格：[架構](docs/ARCHITECTURE.md)、[模型儲存](docs/MODEL-STORAGE.md)、[網頁與 API](docs/WEB-API.md)。規格中的後續功能以實作報告的狀態為準。

CPU 已交付範圍見 [混合規格](docs/CPU-HYBRID.md) 和 [實作狀態](docs/CPU-STATUS.md)；auto 成本模型與完整 NUMA 調校保留後續。
