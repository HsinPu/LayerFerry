# 01　專案結構與模組介面

[架構總覽](../architecture.md) · [模型載入](02-gguf.md) · [記憶體配置](03-placement.md) · [專家調度](04-experts.md) · [長上下文](05-context.md)

這六份文件定義建議實作契約。目錄、型別、操作和測試名稱均為設計，儲存庫尚無可執行引擎。第一條完整路徑是 Windows x64、文字、單序列、貪婪解碼。P0 用原始 GGUF 兩片評估 llama.cpp，P1 建立獨立參考，P2 才驗收雙卡執行。各類權重的來源及計算者見[模型分配](06-model-placement.md)。

## 1. 目錄與依賴方向

建議核心採 C++20 和 CMake。CUDA、llama.cpp 由各自的轉接層引入。Python 只用於產生小型參考資料和分析報告。先做離線檢查與計畫，讓沒有 CUDA 的機器也能檢驗契約。

```text
LayerFerry/
├─ CMakeLists.txt                建置入口與產品版本
├─ cmake/                        固定後端 revision、編譯選項與架構
├─ include/layerferry/           公開契約、Result、識別碼與唯讀描述
├─ src/
│  ├─ cli/                       參數、組態合併、結束碼與輸出
│  ├─ model/                     GGUF 目錄、Qwen4 規則、詞表與輸入識別
│  ├─ storage/                   只讀區段、列快取、非同步讀取與取消
│  ├─ hardware/                  裝置、NUMA、預算快照、傳輸校準
│  ├─ planner/                   純計算的配置搜尋與驗算
│  ├─ runtime/                   Engine、請求、取樣、取消與事件
│  ├─ experts/                   派送批次、路由合併、熱度統計
│  ├─ context/                   序列、分頁、恢復與檢查點
│  ├─ backends/
│  │  ├─ llama/                  固定版本 C API 轉接與能力檢測
│  │  ├─ native/                 必要時接 GGML、CPU 及 CUDA 算子
│  │  └─ fake/                   測試專用的容量與事件模擬器
│  └─ telemetry/                 結構化事件、樣本與摘要
├─ tests/
│  ├─ fixtures/                  合成小檔、固定路由、裝置快照
│  ├─ reference/                 獨立 FP32 參考與期望值
│  ├─ unit/                      無模型、無 GPU 的契約測試
│  └─ integration/               明確指定模型與裝置的實機測試
├─ tools/                        校準與報告比較
└─ docs/                         設計、研究及可公開的資料表
```

| 建置單元 | 可以依賴 | 不得承擔的責任 |
| --- | --- | --- |
| 契約、模型索引、規劃器 | 標準型別、唯讀檔案介面、注入的快照 | 啟動 GPU、讀環境決定配置、直接呼叫模型 |
| 硬體與後端 | 契約、平台與算子函式庫 | 自行改模型、縮短上下文、改變計畫後繼續報成功 |
| 執行期 | 契約、規劃器、後端抽象、狀態與派送 | 在同一請求混合兩套狀態所有權 |
| CLI、工具、遙測 | 公開介面或事件結構 | 保存即將失效的張量指標、重做模型運算 |

公開標頭不暴露 CUDA handle、GGML 張量或第三方結構的記憶體布局。平台工具以穩定裝置識別碼回報，顯示卡編號只在該次啟動時有效。新後端先通過同一組 fake 對照再接實機。

## 2. 共享資料與生命週期

所有範圍採零起算的半開區間 `[begin,end)`。尺寸與檔案位置為受檢查的無號 64 位整數，差額允許負值，時間採單調時鐘的整數 ns。JSON 使用 UTF-8，超過精確可互換整數範圍的欄位一律以十進位字串保存。未取得的量測值使用 `null` 並附原因。

| 契約 | 必要內容 | 建立者與有效期 |
| --- | --- | --- |
| `ModelSpec` | 分片角色、檔案身分、張量視圖、各層幾何、輸入規則、最高位置、必要算子 | model。檢查後唯讀，底層檔案租約保持到最後一個映射釋放 |
| `WeightGroup` | 角色、檔案區間、最小可切分單位、使用層、讀取時機與允許位置 | model 依架構建立。planner 決定常駐及計算位置，實際分配由 backend 回報 |
| `ReadTicket` | 請求與 epoch、輸入身分、列號、來源區段、目的緩衝、讀者與完成事件 | storage 持有至 I/O 排空，消費端再持有結果至最後傳輸完成。預取無權提交序列 |
| `HardwareSnapshot` | 取樣時間、裝置 ID、顯存與 RAM 可用量、處理器群組、雙向傳輸能力、校準識別 | hardware。只供一次規劃，載入前重取動態預算 |
| `BackendCaps` | 後端建置識別、執行模式、支援的算子與型別組合、記憶體布局、可觀測資料、取消與恢復能力 | backend。更換建置、驅動或裝置後重新查詢 |
| `RunSpec` | 目標位置上限、每塊輸入上限、裝置順序、預留、KV 策略、允許的 CPU 分工、驗收模式 | CLI 完成合併後凍結，將使用者硬限制與偏好分欄 |
| `PlacementPlan` | 上述輸入識別、逐層擁有者、專家表、逐池峰值、傳輸路徑、狀態布局、限制與選擇理由 | planner。載入前不可變，實際配置不同需另立計畫 |
| `LoadedModel` | 計畫、實際放置、已配置的池、檔案租約、裝置工作者 | engine 持有。最後一個請求及非同步工作結束後才可銷毀 |
| `Sequence` | `sequence_id`、`epoch`、已提交位置、待送回模型的 token、狀態及配額 | 一個請求一個寫入者。重用槽位前增加 epoch |
| `StepTicket` | `request_id, sequence_id, epoch, version, step_id, [begin,end)`、已保留頁與事件 | 每個步驟只可提交一次或中止一次。完成前持有所有輸入與輸出 |

儲存的計畫以 `schema=1` 識別本文件格式，與產品版本分離。模型識別取有序檔案角色、完整內容摘要及輸入契約。計畫識別再納入後端建置、可用裝置、布局、實際選項和放置結果。各欄以型別和長度區隔，動態時間、路徑別名和顯示名稱不參與身分。相同權重但模板不同會產生不同輸入識別。舊計畫重用前須重新驗算預算，未知 schema 拒絕讀取。

## 3. 介面與控制權

下列為語言無關的簽章。所有可能失敗的呼叫回傳 `Result<T,Error>`。同步回傳成功只涵蓋本次呼叫承諾的範圍，例如提交工作成功仍須等待完成事件。

```text
ModelReader.inspect(source, limits)             → ModelSpec
ModelReader.verify(spec, expected_digests)      → VerifiedModel
DeviceProbe.snapshot(device_ids)               → HardwareSnapshot
Backend.describe(model, devices)               → BackendCaps
Backend.layout(model, candidate)               → LayoutCosts
Planner.solve(model, snapshot, caps, run)       → PlanReport
Planner.validate(plan, model, snapshot, caps)   → ValidatedPlan
Backend.load(verified_model, validated_plan)    → LoadedModel + ActualPlacement
RowStore.open(verified_model, table_plan)      → RowStore
RowStore.issue(scope, ordered_row_ids)         → ReadTicket
RowStore.collect(read_ticket)                  → PackedRows
RowStore.cancel_and_drain(read_ticket)         → DrainReport
Engine.admit(loaded, request)                  → Sequence
Context.begin(sequence, token_range)           → StepTicket
Backend.forward(loaded, ticket, token_ids)      → Completion
ExpertDispatcher.dispatch(ticket, layer, rows) → LayerCompletion
Context.commit(ticket, completion)             → CommittedStep
Context.abort(ticket, cause)                   → AbortResult
Engine.cancel(request_id)                     → CancelReceipt
Engine.close()                                → DrainReport
```

`Backend.layout` 是純查詢。規劃器取得候選布局的成本函式，不持有可執行的裝置物件。`Completion` 包含各層的完成事件、錯誤來源和輸出租約。執行期等完成並驗證後才可提交。結束時先停收新工作，排空傳輸、算子與 CPU 工作池，再回收狀態、模型和映射。

| 交接 | 成功條件 | 失敗時誰負責 |
| --- | --- | --- |
| `inspect → verify → load` | 同一組檔案與目錄、內容摘要相符、驗算過的計畫引用同一模型 | model 關閉未交接的檔案。backend 回收已經接手的配置 |
| `admit → begin` | `request` 含唯一 ID、輸入形式、最大輸出數和停止規則。文字先渲染及分詞，固定 ID 直接驗範圍。配額足夠才發票 | engine 回報拒絕原因，context 釋放未使用的預留 |
| `begin → forward` | token 數恰為 end−begin，輸入版本與票號一致，未取消。每個步驟即使重試也使用新 step_id | 尚未排程的錯誤同步回傳。已送出的工作須回傳可排空的事件 |
| `forward → commit / abort` | `CommittedStep` 回傳新版本、已提交位置、可選輸出及終止理由。`AbortResult` 回傳保留的舊版本或隔離狀態 | context 在排空後回收私有狀態，engine 決定是否可重放 |

| 模式 | 可做的事情 | 禁止推論的結論 |
| --- | --- | --- |
| `inspect` | 解析、建索引、用快照試算。可標記尚未完整驗證的檔案 | 成功解析不代表後端能載入 |
| `managed` | llama.cpp 控制計算圖、KV 和路由。LayerFerry 管理請求與邏輯提交，讀取可取得的實際結果 | 比例參數不能證明精確切點。未觀測的專家或峰值不能列入驗收通過 |
| `controlled` | 後端接受指定層區間、專家擁有者、狀態頁與事件。由 LayerFerry 驅動派送及分頁 | 未通過所需能力檢查時不得靜默退回 managed |

能力按項目回報 `supported / unsupported / unknown`，至少包括 `explicit_splits, logits, exact_layers, expert_dispatch, external_pages, state_restore, device_events`。有原始碼、符號或參數只算候選，需記錄對應驗證才可改為 supported。P0 的相容性探測先以獨立測試工具對固定後端做載入與小輸入檢查，保存版本、輸入與結果。正式執行只能使用已確認的必要能力。P2 驗收要求可證明層區間與傳輸，P3 要求實際 CPU 與 GPU 工作證據，P4 需有跨卡還原測試。

### 磁碟查表的介面

`Backend.load` 對啟用的外部表呼叫 `RowStore.open`，模型結束時排空讀取再關閉來源。`scope` 包含模型、請求、epoch、token 範圍與輸入識別。model 計算列號，storage 只處理已驗證的檔案區間，`PackedRows` 附 token 與頭的原始次序、型別、形狀及租約。前向運算在消費層之前收取結果。預取命中時先核對 scope，未命中則用當前 ticket 的輸入重求。

新增能力項 `external_lookup_rows`、`skip_full_table_load` 及磁碟讀取器的 `direct_read`。三項均確認後才能採用受控的直接讀方案。`IO` 錯誤附操作、分片角色、位移、期望和實際長度。取消時等 I/O、CPU 與 GPU 工作者排空。此能力與 KV 的 `external_pages` 獨立。

## 4. 組態與一次請求

建議操作分為 `inspect`、`plan`、`run`、`bench`。優先序為明確參數、組態檔、已記錄的預設值。重複鍵、未知鍵、負長度、重複裝置和無法滿足的硬限制必須報錯。下例是 P2 目標輸入，裝置名稱為測例別名，模型來源另見[分片清單](02-gguf.md)。

```json
{
  "schema": 1,
  "mode": "controlled",
  "device_order": ["gpu-a", "gpu-b"],
  "cut": 20,
  "gpu_reserve_bytes": [2147483648, 2147483648],
  "context_tokens": 4224,
  "chunk_tokens": 512,
  "kv_policy": "all",
  "cpu_experts": false,
  "weight_policy": {
    "ple": {
      "mode": "disk",
      "io": "direct",
      "cache_rows": 262144,
      "read_bytes": 4096,
      "max_inflight": 32,
      "prefetch_chunks": 1
    }
  },
  "slots": 1,
  "mtp": false,
  "prefix_reuse": false,
  "sampling": "greedy"
}
```

明確給 `cut` 時不得改切點。`auto` 才進入候選搜尋。2 GiB 是每卡示例餘量，工作區需另計。`cpu_experts=false` 僅禁止 CPU 計算路由專家，CPU 仍負責列號、讀取與中轉。`weight_policy` 的儲存模式及快取大小見[第 06 章](06-model-placement.md)。首版只接受一個槽位。帶有媒體、草稿或多槽的輸入在沒有該能力時直接拒絕。CLI 預計把生成內容寫到標準輸出，診斷走標準錯誤，結構化報告送至另行指定的檔案。

### P2 共用案例

1. 先驗兩片與後端能力，核對 GPU A 負責 `[0,20)`、GPU B 負責 `[20,40)`。以實際分詞後 4,096 個輸入與 128 個輸出保留 4,224 個位置。模板及特殊 token 已含在輸入中。
2. 依序送八個 512 token 區塊。每塊先跑 A，再把殘差經選定路徑交給 B。單序列第一版一次只提交一塊。兩卡完成同一區間才更新對外可見位置。
3. 最後一個輸入位置的 logits 產生第一個輸出。若剛好輸出 128 個且未提前結束，另有 127 次單 token forward，共 135 次提交。最後已處理 4,223 個位置，另有 1 個輸出尚未送回模型。
4. 結束時可直接釋放。若要保存完整對話，先把最後一個 token 再送入一次且不再取樣，或把它明確記為待處理尾端。報告分列這次額外運算，不能重複輸出。

貪婪取樣選最大有限 logit，同分取較小 ID。檢查未遮罩值的非有限數，合法遮罩與取樣前的原始 logits 分開保存。遇停止 token 即停止，不把停止控制符顯示成文字。分開記錄取樣數、送回模型數與可見輸出量。基準測試若要求恰好 128 步，另做固定 token 重放，不把提早終止的自由生成填長冒充成功。

### 共用案例的計數對照

若每個位置在 40 層各選 8 位路由專家、各算 1 次共享分支，卡段間每列傳四路寬度 2,048 的 FP16 殘差，則應得到以下計數。假設沒有重試、草稿、快取或額外末尾 forward。數值屬於設計期望，並非裝置量測。

| 階段 | 提交次數 | 實際輸入列數 | 路由筆數 | 共享分支列數 | 殘差單程有效 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 8 | 4,096 | 1,310,720 | 163,840 | 67,108,864 |
| Decode | 127 | 127 | 40,640 | 5,080 | 2,080,768 |
| 合計 | 135 | 4,223 | 1,351,360 | 168,920 | 69,189,632 |

20+20 時每卡負責 675,680 筆路由。若殘差經主機中轉，兩段合計 138,379,264 bytes。另計控制資料、取樣結果及其他用途。若後端使用不同格式或額外融合步驟，須先核對有效列數與實際布局，再分開解釋流量差異。算子呼叫數可因合併而下降，路由筆數仍應相符。

## 5. 錯誤、取消與觀測

引擎依序經過 `Empty → Inspected → Planned → Loading → Ready → Draining → Closed`。在尚未提交的載入失敗時逆序清理，成功清理才可回 Planned。裝置失效或無法確認排空時進入 Failed，禁止重用該實例。請求由 Queued 進入 Prefill，再進入 Decode，最後只出現一個 Finished、Cancelled 或 Failed 事件。

| 錯誤類別 | 例子 | 預定處理 |
| --- | --- | --- |
| `INPUT`、`MODEL` | 非法參數、分片不符、張量越界 | 附欄位、分片與期望值，不分配模型顯存 |
| `CAPABILITY`、`BUDGET` | 無法控制專家、某卡或主機不足 | 列出缺口與可行替代，固定設定下不重試 |
| `PLACEMENT`、`STATE` | 實際切點錯誤、序列位置或 epoch 不符 | 禁止提交，隔離失效資源 |
| `BACKEND`、`NUMERIC` | 算子錯誤、非有限結果 | 排空工作，丟棄尚未提交的結果，保留首個失敗位置 |
| `CANCELLED` | 排隊時取消、傳輸中取消 | 原子標記、停止新派送，等待現有事件。重複取消回傳相同終態 |

每個 `Error` 帶 `category, code, phase, retryable, detail`，可附裝置、層、位置與底層錯誤。取消與提交共用同一個序列鎖決定先後。已交付的文字不能撤回，取消生效後不再交付。慢讀者以有界輸出佇列施加背壓，不得持鎖等待讀者。

事件最少含 `run_id, request_id, sequence_id, epoch, step_id, phase, begin, end, start_ns, duration_ns, device_id, status`。搬運事件另列方向、用途與實際 bytes。不同裝置時鐘不可直接相減，缺少校準時只報主機包圍時間和各卡局部耗時。預設不輸出提示原文、路徑、token 或 logits。診斷重放資料與一般摘要分開。

## 6. 契約驗收

| 編號 | 注入條件 | 預期 |
| --- | --- | --- |
| M1 | 純離線讀取模型目錄與裝置快照 | 不建立 CUDA context，重算計畫一致 |
| M2 | managed 只能回報分配比例 | 可作基準，精確切層測試標為未驗證 |
| M3 | 預計切點 20、實際 21，或要求 controlled 但只支援 managed | 拒絕進入 Ready，報期望與實際 |
| M4 | 在第二張卡載入、最後一塊 prefill、首次 decode 分別注入失敗 | 不洩漏映射與事件，不交付失敗步的輸出 |
| M5 | 已排隊、派送中、提交前後各取消兩次 | 單一終態、無重複提交、槽位不接受舊事件 |
| M6 | P2 共用案例完整生成，另測第一步即停止 | 前者 8+127 次 forward，後者 8+0 次。均不額外取樣 |
