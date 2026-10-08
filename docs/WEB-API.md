---
title: "LayerFerry 網頁功能與 OpenAI API 契約"
documentType: "Reference"
version: "V0.1"
createdDate: "2026-10-07"
lastUpdated: "2026-10-08"
status: "第一版已交付"
author: "Codex"
---

# LayerFerry 網頁與 API

第一版唯一支援 Qwen3.8-Flash-Next（qwen4exp），入口 `http://127.0.0.1:8083/`，OpenAI base URL `http://127.0.0.1:8083/v1`，唯一 model ID `layerferry-qwen38-flash-next-q2`。文字能力與限制見 [Flash-Next 說明](FLASH-NEXT.md)；舊模型 ID 回傳 404。

## Chat

- 對話區支援逐步串流、Markdown／程式碼、複製回答、生成 token 數與速度。
- 支援新對話、瀏覽器本機對話保存／切換、Markdown 匯出；每個請求仍傳完整 messages，不假定後端已有 prefix cache。
- 文字輸入支援 Enter 送出、Shift+Enter 換行、送出／停止、排隊／預填充／生成／錯誤狀態；串流中不誤觸重複送出。
- 0.2.2：文字草稿、附件、讀檔狀態及輸入錯誤按對話 ID 保留在目前分頁。切換 Chat／Monitor／About 或其他對話不丟失草稿；送出前檢查失敗會恢復到原對話。刪除對話清除該草稿，已刪除對話的延遲讀檔結果不再套用。未送出的草稿不包含於 IndexedDB／JSON 備份，重新整理會清除。
- Context 預覽包含服務 instance ID 與模型設定作為有效範圍。重啟後即使 model ID、草稿及輸出上限不變，也會取消舊預覽並重新計算；舊回應或錯誤不再覆蓋新結果。沒有 instance ID 的舊服務，在 About 更新模型 metadata 後重新計算；仍依原本的 30 秒 About 刷新週期。這不影響送出前另做的即時 preflight 檢查。
- Sampling 面板包含 temperature、top_p、top_k、輸出 token 上限、seed。產品預設為 0.6／0.95／20、輸出上限 128；以服務 profile 的實際設定為準。
- Thinking 控制和可收合思考區依模型能力啟用；目前 Flash-Next 非思考 profile 顯示未支援，不能把等待時間當作模型思考內容。
- 文字附件在瀏覽器讀取為文字，再加入 messages；初始限制 1 MiB，超過 context 顯示錯誤。這不等於 OpenAI Files 或圖片 API。
- 瀏覽器保存對話與個人 sampling；單次請求欄位優先於引擎預設，網頁修改不自動影響其他 API 客戶端。
- Markdown 不執行模型產生的 HTML。串流解析須處理跨封包 UTF-8／SSE 分界和網路中斷；停止用 AbortController，後端必須釋放該請求 KV。

## Monitor

| 區域 | 必要內容 |
| --- | --- |
| 引擎狀態 | Unloaded／Loading／Idle／Queued／Prefill／Decode／Error，執行中 request ID、排隊數 |
| 速度 | 最近請求的 Prefill／Decode tokens/s、TTFT、排隊與總耗時 |
| GPU | 使用率、已用／總 VRAM、溫度、功率、可用時的 PCIe 傳輸 |
| CPU／RAM／磁碟 | CPU、RAM 使用量，磁碟讀寫速率 |
| 專家快取 | 容量、resident 專家數、decode 命中率、miss、H2D bytes／等待時間 |
| Context | 當前請求已使用 tokens／有效 context 上限，和 KV 已配置量分開 |
| 近期請求 | 來源 web／api、狀態、prompt／output tokens、實際 prefix reused tokens、速度、耗時、命中率 |

每秒讀取後端快照，短期曲線保留 120 個樣本；近期請求摘要保留最近最多 200 筆。0.2.4 起每輪最多讀兩頁，以本輪成功取得的完整近期列表取代舊列表；任意一頁失敗時保留前一份完整列表，下一輪重新讀取。頁面隱藏時停止輪詢，恢復後補齊近期紀錄。請求列表不保存完整 prompt／回答。硬體採樣使用獨立的 NVML／系統採樣服務，不在 GPU 執行迴圈逐次呼叫 nvidia-smi。

未支援的硬體欄位使用 null／N/A；不要用 0 冒充量測。尚未有請求時速度顯示「尚無請求」。初期沒有跨請求 prefix cache，reused_tokens 為確定的 0；專家命中率不等於 prompt 重用率。命中率要標明 prefill／decode 的分母。

## About

顯示 LayerFerry 版本、模型 ID／revision、adapter、dtype／量化、有效 context、KV、專家快取設定、GPU／CPU／RAM 和能力表。提供 OpenAI base URL、model ID 複製，以及最小 curl／SDK 接入範例。

區分啟動時設定與可逐請求調整的 sampling。MTP、DFlash、工具、思考、圖片、Responses 等能力依真正後端支援顯示；目前 Flash-Next profile 只宣告文字 chat 和 streaming。Flash-Next 在 token budget 和生成時共用 enable_thinking=False 模板，不提供 high / medium / low 思考控制。API key 若日後啟用，不由 About 回傳明文；網頁輸入只保存在目前會話記憶體。

## 前後端分工與目錄

```text
web/src/
  pages/          ChatPage、MonitorPage、AboutPage
  components/     MessageList、Composer、SamplingPanel、MetricCard、TimeSeries
  api/            OpenAI chat 客戶端、自有 status／metrics 客戶端
  hooks/          生成／停止、監控輪詢、對話保存
  styles/         自訂版面、顏色與響應式樣式
  types/          OpenAI 與監控的型別
web/public/       靜態資源
web/tests/unit/   SSE 解析及狀態測試
web/tests/e2e/    網頁端到端測試
```

前端採 React／TypeScript／Vite；Python FastAPI 路由不直接做 GPU 運算。正式版建置到 web/dist，FastAPI 同源提供靜態網站，API 路由優先於前端 fallback。[Vite 文件](https://vite.dev/guide/)、[FastAPI 靜態檔案文件](https://fastapi.tiangolo.com/tutorial/static-files/)

## OpenAI 相容契約

下述是 LayerFerry 的文字 Chat Completions 相容子集；相容性需由 SDK／LiteLLM 實測，不能只因端點名稱相同就宣稱所有 OpenAI 功能可用。[OpenAI Chat Completions 參考](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)

### 必要端點

| 方法／路徑 | 行為 |
| --- | --- |
| GET /health | 回報存活與 readiness；模型未就緒可回報 503 |
| GET /v1/models | object=list，data 含已配置的部署 model ID、object=model、created、owned_by=local |
| GET /v1/models/{model_id} | 取得單一已配置模型；未知 ID 回報 404 |
| POST /v1/chat/completions | 同一端點支援非串流 JSON 與 stream=true SSE |

初始部署別名預定 `layerferry-qwen38-flash-next-q2`；真正 ID 從 configs 和 /v1/models 取得，不把所有 Hugging Face 名稱當作有效部署。模型尚未載入時 About／Monitor 仍可查看狀態，但生成不能回傳假回答。

### 請求欄位

| 欄位 | 第一版規則 |
| --- | --- |
| model | 必填，必須是配置的 model ID |
| messages | 必填非空；文字 system／user／assistant，角色順序與 chat template 須驗證 |
| temperature | 0–2，0 為 greedy |
| top_p | 大於 0、小於等於 1 |
| max_tokens／max_completion_tokens | 正整數，同義輸出上限；兩者同時提供回報 400，缺省使用引擎預設 |
| stream | 預設 false |
| stream_options.include_usage | stream=true 時可要求最後 usage chunk |
| stop | 字串或最多四個字串；停止字串不回傳為答案文字 |
| seed | 可選整數；不保證跨硬體／版本完全一致 |
| n | 第一版只接受 1 |
| top_k | LayerFerry 擴充參數，非 OpenAI 標準；0 表示停用，正整數不得超過詞彙表大小 |

缺省 sampling 讀取單次請求開始時的設定快照。prompt 包含 chat template 的 tokens，輸入加輸出預算不得超過有效 context；超過就回報 400，不默默裁剪。未支援的非空 tools、tool_choice、圖片內容、reasoning_effort、非零 penalties 等須明確回報不支援；不能收下欄位卻完全忽略。

### 非串流回覆

必須包含 id、object=chat.completion、created（Unix 秒）、model，以及 choices[0] 的 index、message.role=assistant、message.content、finish_reason。正常結束為 stop，達到輸出上限為 length；usage 包含 prompt_tokens、completion_tokens、total_tokens，以引擎計數，不重新 tokenize 答案猜測。

以下只示範形狀，不是實測結果：

```json
{
  "id": "chatcmpl-example",
  "object": "chat.completion",
  "created": 0,
  "model": "layerferry-qwen38-flash-next-q2",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "你好"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
}
```

實際 created 使用請求建立時間；實際 token 數由 tokenizer／引擎回報。加入 x-request-id，供 Monitor 對照。KV reuse 另有實際計數時才提供 cached_tokens；不能把權重快取命中換算成 token usage。

### SSE 串流

Content-Type 為 text/event-stream，事件使用 `data: <JSON>` 和空白行分隔。所有 chunk 使用相同 id／model／created，object=chat.completion.chunk。先送 assistant role，再送 delta.content，結束 chunk 的 finish_reason 為 stop 或 length；請求 include_usage 時，附 choices=[] 的 usage chunk，最後 `data: [DONE]`。

0.2.2 網頁按本引擎的文字 n=1 契約驗證事件：非 usage chunk 僅一個 index=0 choice，首事件必須是 assistant role，delta 僅接受 role／content（content 可為 null），finish_reason 僅 stop／length。有效首事件受理後才提交編輯／重試的歷史替換；usage-only 不能受理新請求，usage 只能在 finish 之後出現一次。結束後再送 content 或重複 usage 會拒絕。有效首事件後的中斷仍保留新的部分回答與未完成標記。

客戶端須可以使用官方 SDK 解析 delta.content 和 usage，不能混入自定義 Monitor 事件或其他 JSON 形狀。stream=true 的非 usage chunk 可將 usage 留空；未正常完成的中斷，不偽造完整 usage 或 [DONE]。[OpenAI Python SDK 串流型別](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/chat_completion_chunk.py)

### 錯誤、取消與佇列

HTTP error body 使用下列 envelope：

```json
{"error":{"message":"Unknown model","type":"invalid_request_error","param":"model","code":"model_not_found"}}
```

400 用於參數／context，401 用於啟用 key 後的驗證失敗，404 用於模型／路徑不存在，429 用於有界佇列已滿，503 用於模型未就緒，500 用於執行失敗。參數錯誤應在串流 header 送出前驗證。

若已開始串流後發生錯誤，以 SSE error envelope 後關閉連線，不能偽裝成正常 stop。瀏覽器或 SDK 中止連線時，取消其佇列項目／運行工作；等已提交 GPU 工作安全完成再釋放 KV。Monitor 記錄 cancelled，OpenAI finish_reason 不新增非標準 cancelled 值。

Web 和 API 共用單 worker、佇列深度候選 4。多人可同時連線並排隊，這不表示 GPU 同時執行多個請求；未來 continuous batching 另行實作。

### SDK 接入範例

以下為已實作並經真實 SDK 驗證的本機 API 用法：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8083/v1", api_key="local")
stream = client.chat.completions.create(
    model="layerferry-qwen38-flash-next-q2",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=128,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

local 是目前 loopback 無驗證服務的 SDK 占位字串。LiteLLM 接入使用 openai provider 加本機 api_base；SDK 和既有 LiteLLM 客戶端轉送已驗證，證據見 IMPLEMENTATION.md。

## 自有監控 API

| 端點 | 回傳內容 |
| --- | --- |
| GET /api/status | 引擎狀態、readiness、執行中 request、queue_length |
| GET /api/metrics | sample_time、單位明確的硬體與引擎指標，可缺省欄位用 null |
| GET /api/requests?limit=20&cursor=... | 有界近期請求摘要；limit 上限 100，cursor 使用單調序號 |
| GET /api/about | 版本、模型／revision、有效設定、硬體、capabilities、base URL |

0.2.3：四個監控端點的回覆都包含頂層 `instance_id`，為建立服務時產生的 UUID hex。同一服務保持不變，新服務有新識別碼；請求 `sequence` 和分頁 cursor 僅在該服務內有意義。網頁偵測識別碼改變後清除舊請求／效能樣本，重新讀取最近最多 200 筆及 About，保留本機對話與草稿。短暫 HTTP 錯誤不會當成重啟；跨識別碼的分頁或輪詢快照會拒絕合併並重試。網頁仍可讀取未提供識別碼的舊服務，但舊服務無法可靠辨識重啟。

0.2.4：同一服務亦每輪重新取得近期列表，而非持續合併最新一頁。斷線、第二頁失敗及恢復可見後，不沿用「已完成首次分頁」狀態；成功取得完整分頁後淘汰不在近期視窗內的摘要。正常少於等於 100 筆時僅需一頁，超過時讀兩頁；每輪仍有最多 200 筆的上限，沒有新增永久歷史保存。

OpenAI models 端點保持標準形狀，context／思考／工具等部署能力使用自有 About 資料。初期能力為 chat=true、streaming=true，tool_calling／reasoning／vision／responses=false。任何能力開啟都需要對應模型和契約驗證。

## 驗收

- Chat 可以送出、串流、停止、新建／切換／保存／匯出對話；參數改變確實出現在發送的 request。
- Chat 和 OpenAI SDK 同時請求時，Monitor 正確顯示兩個來源和排隊，KV 不串用。
- Monitor 的數據與 Runner／NVML 對照；空白、未載入、缺失傳感器與斷線都有明確狀態。
- About 顯示實際模型與 context，複製的 URL／ID 可以用於 API；不宣告未完成能力。
- 官方 OpenAI Python SDK 可完成 models.list、非串流和 SSE；LiteLLM 能轉發兩種模式。
- 驗證超 context、未知模型、佇列滿、SSE 跨封包、中止及引擎錯誤；unsupported 欄位明確失敗。
- 鍵盤可操作三個頁面及採樣控制；狀態不只靠顏色，窄螢幕可以使用。

## Strata 參考截圖

擷取來源為本機 http://127.0.0.1:8081/，日期 2026-10-07、Asia/Taipei。截圖保存於 [references/strata-20261007](references/strata-20261007/README.md)，JPEG 原始檔和 SHA256 記錄在 manifest.json。

截圖是功能參考和當時畫面，不是 LayerFerry 已實作的頁面，也不是新的性能 benchmark。

## 變更記錄

| 版本 | 日期 | 說明 |
| --- | --- | --- |
| V0.1 | 2026-10-07 | 新增 Chat／Monitor／About 功能、OpenAI API 範圍、串流及錯誤契約、前端目錄與驗收門檻。 |


## 0.2.0 Context 與對話管理

`POST /api/token-budget` 接受 `model`、文字 `messages`、`max_tokens`（或 `max_completion_tokens`）；角色、參數與模型驗證沿用 Chat Completions。模型未就緒為 503，壞參數為 400。使用模型本機 tokenizer 與 chat template 的實際 token 數，不建立推理 Job、KV 或改變請求歷史。

回傳：`model`、`tokenizer=model_chat_template`、`prompt_tokens`、`max_tokens`、`max_context`、`total_tokens`（輸入加預留輸出）、`remaining_tokens`、`excess_tokens`、`fits`。有效但超限的預覽仍為 HTTP 200／fits=false；真正 Chat Completions 超限為 HTTP400／error.code=context_length_exceeded／param=max_tokens。API 不裁剪歷史。

Chat 草稿／附件／輸出上限變動後更新 Context 預覽；每次送出再作新的預算檢查。預檢失敗保留草稿，不新增問題。伺服器在接收串流前拒絕的新輪次標記為不納入後續 Context；舊版保存的無 request ID 錯誤輪次也可恢復。

對話可改名、確認刪除；問題可編輯重送、重試、整輪移除、排除／重新納入 Context；回答可重新生成。編輯／重試較早問題會替換其回答及後續訊息，介面先提示；驗證或 HTTP 接收失敗時保留原內容。取消後已接收的部分回答保持未完成標記。

JSON 備份包含全部瀏覽器本機對話與訊息 metadata，不含偏好設定或模型。0.2.1 保留 `layerferry.conversations`／version=1 的舊 JSON 相容性與單檔 10 MiB 邊界，取消 500 個對話／10000 則訊息的額外限制。超過 10 MiB 的本機資料自動匯出單一 JSONL，格式 `layerferry.conversations.stream`／version=1，每則紀錄最多 10 MiB。JSONL 按紀錄逐段讀取，檢查來源 ID、訊息／對話數與完整結尾；全部驗證完成才以新 ID 新增副本，損壞或不完整檔案不會新增部分對話。原紀錄保留，生成中狀態恢復為 stopped。Markdown 匯出保留。IndexedDB schema 仍為 v1，舊資料無需搬移。多分頁同時編輯同一對話尚未提供合併功能。

0.2.1 本機保存有 150ms 的靜止等待與 1000ms 的最大排程等待；持續串流不會使保存一直延後，慢速保存會序列執行並合併待存的最新快照。刷新後可還原最近完成保存的問題與部分回答為 stopped；最新尚未提交的 tokens 仍可能丟失，不會自動重送推理。pagehide／隱藏分頁另會嘗試 flush，不能保證突然斷電或瀏覽器強制關閉時最後一次保存完成。

HTTP 200 並不等於有效串流：前端先檢查 SSE Content-Type／body，再等待第一個通過格式驗證的事件，才提交編輯／重試對原回答的替換。HTML、JSON、空回覆、第一個錯誤或格式錯誤事件都保留原回答及後續訊息。有效串流接收後的中斷仍保留新回答的部分內容與未完成標記。

自動 UI 回歸：`cd web; npm.cmd run test:ui`。測試使用獨立無頭 Chrome／獨立 IndexedDB、隨機本機測試 port 與固定 HTTP 引擎，不改使用者的實際對話或執行 GPU 推理。真實模型計數與 SDK／取消另用 scripts/validate_live_api.py 驗證。
