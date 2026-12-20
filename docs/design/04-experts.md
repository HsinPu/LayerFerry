# 04　CPU／GPU 專家調度

[模組契約](01-modules.md) · [模型規格](02-gguf.md) · [放置計畫](03-placement.md) · [步驟提交](05-context.md)

本章規定 `controlled` 模式如何把每層的路由結果送到唯一的計算位置，再收回相同順序的結果。`managed` 模式由後端執行整層，只記錄實際可觀測的部分。先以固定權重驗證正確性，再用相同資料量比較不同放置方式。下列數字為 Q8 設計測例。

## 1. 工作單位與所有權

通用調度器按[模型分配表](06-model-placement.md)讀取各層的專家數、top-k、共享分支與允許的計算位置。以下 40 層、256 選 8、單一共享分支是本機 Qwen4 的具體設定。PLE 屬於可從 token 預先求列號的查表權重，與依當層輸入選出的路由專家使用獨立的佇列、容量及命中指標。首版不把未放進 GPU 的專家自動轉成硬碟讀取。

每層由 `layer_owner` 持有殘差、注意力或循環狀態、路由器、共享專家及最終合併區。A 的擁有者隨切點改變，B 的主幹固定在主卡。不得把第 0 張卡寫死為所有層的合併端。

| 物件 | 必要欄位 | 約束 |
| --- | --- | --- |
| `ExpertKey` | `layer_id, expert_id` | 40 × 256 個鍵。共享專家另列，不占選取名額 |
| `ExpertLocation` | `key, storage, compute, replica_ids, weight_views, plan_id` | 記錄原始位置、實際運算裝置和三個矩陣的視圖。副本不得造成重複執行 |
| `Route` | `ticket_id, layer_id, row, slot, expert_id, weight` | row 是本塊列號，絕對位置為 begin + row。slot 是原始 top-8 次序 |
| `DispatchBatch` | `destination, row_map, expert_offsets, assignments, input_lease, output_lease, result_kind` | 一個目的地可含多位專家。保留反向索引及輸出是否加權 |
| `LayerCompletion` | `ticket_id, layer_id, plan_id, events, received_mask, first_error` | 每列 8 個路由位元與一個共享完成位元。CPU 工作、傳輸與 GPU 都完成才可合併 |

`ticket_id` 對應 `(request_id, sequence_id, epoch, step_id)`。同一層、同一列、同一 slot 只允許填入一次。計畫載入時要求 10,240 個鍵完整覆蓋、每鍵一個計算者、gate／up／down 同一計算者，且具備對應的量化算子。禁止只把部分權重搬到遠端後假設該處能直接計算。

| 策略 | 執行位置 | 值得驗證的成本 |
| --- | --- | --- |
| A | 全部專家在各層擁有者。單卡時只有一段 | 層段交接，無逐層遠端專家傳輸 |
| A 加 CPU | 未放進該段 GPU 的專家在 CPU，權重留 RAM | 每層輸入、結果、CPU 排隊及等候時間 |
| B | 路由專家固定分給主卡、輔助卡或 CPU | 每層跨卡回傳和同步。主卡須先放得下所有固定成本 |

P2 先做 A，P3 在同一切點下測 A 加 CPU。B 須另列實驗，不能把其他卡的剩餘空間直接加到 A 的容量。

## 2. 載入前的靜態選擇

1. **均勻基準**。每個層段依 `(expert_id, layer_id)` 遞增輪流放入各層。單位相同時任兩層常駐數相差至多一位。依[實驗 E4](../research.md)限制原編碼路由權重的 100%、75%、50%，等大單位分別有 10,240、7,680、5,120 位。20+20 且均分 75% 時每卡 3,840 位，每層 ID 0–191 在本卡。若硬體無法滿足指定比例，該組報容量不足。
2. **獨立校準**。繁中、程式、長文各自分開記錄 prefill 和 decode 的 `(layer, expert, rows_in_group, calls)`。固定模型、模板、分塊與輸入版本。校準與驗收資料不可重疊。未量測時只用均勻順序，[本機初始化表](../qwen4-workstation.md)不算頻率樣本。
3. **排序**。對每個工作負載 i、階段 p 和合併列數 n，記錄每請求平均呼叫數 `f[i,p,e,n]`。量測同一批工作分別放在本卡及遠端時，自輸入可用至結果可合併的時間差 `delta_ns`。負值照實保留。依下式由大到小放入，同分按基準順序。若只量得次數，可另列頻率排序，但不可混充節省時間。
4. **驗算**。按實際打包和對齊後的 bytes 重新核對每卡、主機及固定頁。整層粒度的後端合計整層分數及成本。輸出排序依據及各裝置的完整對照表，請求期間固定。多個專家共用輸入、CPU 與 GPU 可能重疊，分數只用於選擇候選，端到端收益必須重測。

```text
gain_ns[e] = sum over i,p,n of workload_weight[i] × f[i,p,e,n] × delta_ns[i,p,e,n]
priority[e] = gain_ns[e] / device_bytes[e]
```

策略 B 另用同一批路由重放，先固定主卡必需權重。按預估工作時間由大到小分配專家，對每個可容納的位置重算該層預估最慢分支加合併時間，選增加最少者。同分先主卡、再輔助卡、再 CPU。沒有跨卡傳輸樣本時只做容量試算，不建議啟用 B。

## 3. 路由與合併的數值契約

本機模型每列輸入 x 為寬 2,048 的 FFN 輸入，與跨層的四路殘差分開。依 [Qwen4 FFN 圖](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp#L1110-L1154)與 [MoE 權重計算](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-graph.cpp#L2090-L2200)建立參考，包含選取後正規化與獨立的共享閘門。

```text
logits = router(x)
p = softmax_fp32(logits − max(logits))
ids = first 8 by descending p, then ascending expert_id
w[s] = model_scale × p[ids[s]] / sum(p[ids[0..7]])
F(e,x) = down_e(SiLU(gate_e(x)) ⊙ up_e(x))
routed = sum in slot order of w[s] × F(ids[s],x)
result = routed + sigmoid(shared_gate(x)) × F(shared,x)
```

- 路由器只運算一次。參考計算使用 FP32，未啟用縮放時取 1。驗證 256 個有效分數、8 個相異且合法的 ID、非零有限分母及有限權重。共享閘門只作用一次，不參與路由正規化。
- 同分取較小 ID 是 LayerFerry 的可重現參考規則。測後端時另記第 8、9 名分差與選取集合，不能假定不同 kernel 的同分排序一致。輸出有非有限值時報 `NUMERIC` 並標出第一個錯誤層和列。
- 嚴格路徑回傳 `raw_per_slot`，擁有者按 slot 0–7 順序用 FP32 加權再加共享結果。優化路徑可回傳 `weighted_per_row` 和涵蓋的位元遮罩，遠端先按 slot 加權，擁有者只加各裝置部分和。禁止依目的地重新正規化。每個批次明示種類，不可把部分和再乘一次權重。優化路徑須另通過誤差驗收。

## 4. 每層派送演算法

```text
check ticket, plan, layer, row bounds and cancellation
compute routes on layer_owner
for each (row, slot) in original order:
    d = placement[layer, expert_id].compute
    count[d, expert_id] += 1
    remember row once per destination
exclusive_scan counts within each destination
stable_scatter assignments with inverse (row, slot) and compact input index
reserve all buffer and queue credits or split by rows
launch local experts, shared branch and destination transfers
await every required CPU task, copy and device event
verify masks, identities, shapes and values
merge on layer_owner and signal completion
```

對 N 列建立 8N 筆工作。用計數、前綴和、穩定填入三步分組，同一專家的列順序不變。分組時間與索引空間為 `O(8N + D×256)`，D 為目的地數，另計向量與工作區。512 列有 4,096 筆工作，單 token 有 8 筆。估算最壞狀況時容許所有列都要送到同一遠端，不能用平均命中率縮小緩衝。

例如 512 列全部需送 CPU 時，一份 FP16 輸入為 2,097,152 bytes。若所有路由均由 CPU 處理，嚴格路徑未拆批時，單份 FP32 結果最多 `512×8×2048×4 = 33,554,432` bytes。改為每列部分和則最多 4,194,304 bytes。主機與 GPU 各有副本時要分池計費。整個請求的累計工作量可用[共用案例](01-modules.md)核對。

1. **保留資源**。依裝置 ID 與池 ID 固定順序一次取得所有額度。有一項不足就全數歸還，從最早列開始縮小子批次或排隊。只剩一列仍超過池上限時報 `BUDGET`。等待端不得占住工作者需要的佇列或鎖。子批次共用原 ticket，在整層完成前不得發布部分狀態。
2. **本地運算**。prefill 將同一專家的多列交給分組矩陣乘法，decode 優先採用已校準的小批次或矩陣向量運算。共享分支與路由分支共用唯讀輸入，沒有命中的目的地不派空工作。相同來源列到同一目的地只傳一次。
3. **CPU 路徑**。擁有者打包後，等裝置至主機的拷貝完成才喚醒工作池。每組由一個工作項負責，若內部分片則各自寫不重疊的輸出並等待全部分片。禁止同時開外層工作池和無限制的內層 BLAS 執行緒。完成後將結果傳回擁有者才可歸還固定頁。
4. **跨卡路徑**。對本機兩個方向均無 peer access 的快照，輸入與輸出各走「來源 GPU → 主機固定頁 → 目的 GPU」。每段有獨立完成事件和 bytes。若另一次探測可直傳，重新校準後另列結果。跨卡專家傳輸與跨層殘差分開統計。
5. **完成與取消**。事件回來時核對 ticket、層、計畫和位元遮罩。重複、遺漏或異常結果禁止提交。取消、逾時或任一分支失敗時停止新派送，記下首因，排空已提交的工作再[中止步驟](05-context.md)。舊 epoch 的事件只能釋放自己持有的租約。無法排空的工作者與記憶體隔離，不交下一個請求。

### CPU 拓撲與時間校準

本機有兩個 CPU 封裝、36 個實體核心、72 個邏輯處理器。依 [Windows 處理器群組](https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups)和[本機拓撲](../qwen4-workstation.md)建立 `(group, logical_id, core, package, numa_node)` 表。64+8 的群組界線不能用來代表 36+36 的封裝界線。先每個實體核心一個工作者，分別測單封裝、雙封裝、啟用 SMT。按權重實際落點優先交本地工作者，跨節點取件須記錄來源和目的節點。

對 1、2、4、8、16 至 C 的倍增列數及實際尾批，分開校準排隊、打包、傳輸、算子、合併與並行干擾。分支時間從同一個輸入就緒點量到該分支結果可讀，含等待。層耗時看最慢分支再加合併及不可重疊的前置工作。不能把可能重疊的時間直接相加。

**後續動態換入實驗**只在固定放置通過後啟用。可在 prefill 的批次邊界比較 CPU 本地運算與上傳權重後 GPU 運算。後者需計入騰出空位、實際上傳、重排、佇列和被換出專家的再載入成本。缺少同負載樣本、沒有空間或預估收益不超過量測波動時保持靜態。更換必須等舊使用者歸零，發布新對照表代次後才接下一批。此實驗需獨立計畫及回復策略，首版關閉。

## 5. 可手算的兩列測例

固定單層路由，不使用真實模型權重。CPU 負責 ID 2、5、9，其餘在擁有者。每個 slot 的權重為 1/8，令每位專家的單一輸出分量為 `expert_id + 1`。共享分量 2，閘門輸入 0，貢獻為 1。

| 列 | 路由 ID | CPU 加權分量 | GPU 加權分量 | 加共享後 |
| --- | --- | ---: | ---: | ---: |
| 0 | 0、1、2、3、4、5、6、7 | (3+6)/8 = 1.125 | 27/8 = 3.375 | 5.5 |
| 1 | 4、5、6、7、8、9、10、11 | (6+10)/8 = 2 | 52/8 = 6.5 | 9.5 |

CPU 的三組列數為 1、2、1，GPU 處理 12/16 筆，兩列都要等 CPU。這能檢查「75% 路由在 GPU」與「多少列要等 CPU」兩個指標。若向量寬 2,048，FP16 輸入合計 `2×2048×2 = 8,192` bytes。嚴格回傳四份 FP32 結果要 32,768 bytes，改為兩份 FP32 部分和要 16,384 bytes。另計路由及事件資料。三位 CPU 專家的權重上傳量應為 0。

## 6. 調度驗收

| 編號 | 測試 | 判準 |
| --- | --- | --- |
| D1 | 建表後刪一鍵、加一重複鍵、缺少 down 視圖 | 在載入前拒絕並定位鍵，正常表每鍵僅一個計算者 |
| D2 | 兩列測例、交換完成順序、打散成單列 | 嚴格模式逐項相同，優化模式通過固定容差。遮罩無重複、傳輸量符合上表 |
| D3 | 全本地、全 CPU、同專家跨列、CPU 與輔助卡同時參與 | 每層恰有 8N 路由與 N 個共享結果。空目的地無傳輸，B 兩方向可追溯 |
| D4 | 路由同分、越界、重複 ID、NaN、遲到及重複事件 | 同分符合參考規則或列出後端差異。非法結果不得提交，舊事件不污染新請求 |
| D5 | 固定頁不足、CPU 工作失敗、傳輸中取消、緩衝重用 | 有界拆批或返回錯誤，不死鎖，不讀寫已釋放緩衝，不重送已完成的工作 |
| D6 | E4 以相同輸入比較 100%、75%、50% | 分階段列出逐裝置工作數、實際路由占比、等待 CPU 的列與層占比、傳輸 bytes、時間及峰值。P3 須有兩卡與 CPU 的實際算子證據 |

驗收保留每層首個差異的列、slot、權重、計算者及最大絕對與相對誤差。小模型 FP32 採 `abs(actual−ref) ≤ 1e−5 + 1e−5×abs(ref)`。量化路徑依[總體驗收](../architecture.md)在獨立校準集固定容差。缺少內部量測時標記未驗證，不把派送意圖當作實際計算。
