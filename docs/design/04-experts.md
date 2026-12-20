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
| `Route` | `ticket_id, visit_id, physical_layer_id, ticket_row, slot, expert_id, weight` | ticket_row 按[微批次與裁列映射](01-modules.md#f03-微批次與裁列映射)反查，位置為該票 begin 加 ticket_row。slot 是原始 top-k 次序 |
| `DispatchBatch` | `destination, row_map, expert_offsets, assignments, input_lease, output_lease, result_kind, cast_site_id` | 一個目的地可含多位專家。保留反向索引及輸出是否加權 |
| `LayerCompletion` | `ticket_id, visit_id, state_id, plan_id, events, received_mask, first_error` | 每列 8 個路由位元與一個共享完成位元。CPU 工作、傳輸與 GPU 都完成才可合併 |

`ticket_id` 對應 `(RequestKey, sequence_id, epoch, step_id)`。同一造訪、同一原始列、同一 slot 只允許填入一次。計畫載入時要求 10,240 個鍵完整覆蓋、每鍵一個計算者、gate／up／down 同一計算者，且具備對應的量化算子。禁止只把部分權重搬到遠端後假設該處能直接計算。

上述簡寫適用每個實體層只執行一次的 Qwen4，`visit_id = layer_id`。支援[重複造訪與狀態鍵](06-model-placement.md#f20-重複造訪與狀態鍵)時，權重與位置按實體鍵查詢，派送、回執、合併遮罩及狀態版本再帶 `visit_id` 與 `state_id`。D1 與 D4 要把前一次造訪的遲到回執送進下一次，驗證不能代填新結果。首版未實作這種模型時在載入前拒絕。

| 策略 | 執行位置 | 值得驗證的成本 |
| --- | --- | --- |
| A | 全部專家在各層擁有者。單卡時只有一段 | 層段交接，無逐層遠端專家傳輸 |
| A 加 CPU | 未放進該段 GPU 的專家在 CPU，權重留 RAM | 每層輸入、結果、CPU 排隊及等候時間 |
| B | 路由專家固定分給主卡、輔助卡或 CPU | 每層跨卡回傳和同步。主卡須先放得下所有固定成本 |

P2 先做 A，P3 在同一切點下測 A 加 CPU。B 使用獨立的[跨卡專家計畫](03-placement.md#f19-跨卡專家計畫)，須另列實驗，不能把其他卡的剩餘空間直接加到 A 的容量。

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

### 從邏輯專家到實體位置

[Strata 的專家來源驗證](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/core/expert_source.cpp#L222-L272)會檢查多層快取重疊，[可變槽位](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/expert_cache.hpp#L97-L115)還區分可用容量。同一位專家要有下列兩張互相可逆的表。

1. `(layer, expert) → (compute, local_slot, generation, replicas[])`。依計算裝置、層、原始 ID 排序產生緊密編號，無關路由 slot。每份副本帶 `allocation_id, memory_kind, [gate,up,down]`，各段有檔案範圍、實際位移、步幅、型別及對齊。融合格式需附拆分描述。路由時只能查這一版的表。
2. `(compute, layer, local_slot, generation) → expert`。打包後驗證反查、每一段的邊界與內容、別名及重排暫存。D1 額外測同層 CPU 收到 ID 2、5、9，對應本地編號 0、1、2。只有來源區段也連續且屬於同一份已驗證檔案，才能合併為一次連續讀取。修改其中一段的 ID、對調 up／gate 或重放舊代次，必須拒絕。

| 觀察到的資料流 | 計算者與必記成本 | 首版處置 |
| --- | --- | --- |
| 顯存常駐，GPU 直接算 | GPU 算子、槽位、權重 bytes | A |
| RAM 常駐，送入啟動值並回收結果 | CPU 工作項、向量來回 bytes、等待 | A 加 CPU |
| RAM 權重先上傳再算 | GPU 算子、缺失權重上傳、暫存與重排 | 獨立實驗 |
| GPU 透過映射存取主機固定頁 | GPU 算子、固定頁、實測遠端讀取流量，未觀測時填 `null` 並附原因 | 獨立實驗 |
| 輔助卡持有專家 | 輔助 GPU 算子、輸入與回傳事件 | B |

[未命中時分配 CPU 與 PCIe 工作](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/pcie_share_rule.hpp#L1-L6)及[獨立 q4lite 的遠端讀](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/q4lite/q4_tier.hpp#L1-L10)是不同機制。b11941 的 [MoE 快取](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-graph.cpp#L2413-L2448)也可能上傳缺失權重。P3 的混合組另做固定路由測試，逐層核對事件。若原始 Q8 單位有 3,342,336 bytes 的傳送，不能只把它記成 4,096 bytes 的一列 FP16 輸入。分列權重常駐率、路由執行占比和等待 CPU 的輸入列比例。

**熱度資料的有效期限。** [Strata 的熱度頁面](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/expert_heat.py#L1-L7)可讀排序資料，不能由名次回推頻率。LayerFerry 固定 `模型摘要、層幾何、輸入組別、階段、實際分塊、算子建置、邏輯轉型表、裝置拓撲、樣本數與單位`。原始次數、時間單價和最後排序分開保存。模型、幾何或會改變路由輸入的轉型表不符整份拒用，成本環境變更則保留相容次數但重測時間。未觀察鍵以穩定順序補齊且標未知。保留集分別比較均勻、熱門和按節省時間排序，記錄逐層最差等待，禁止把初始化均勻名次當作路由實測。

### F06 專家容量與三裝置證據

`cpu_experts` 是 CPU 路由專家的執行許可。`strategy=A` 搭配該許可時，依最終鍵表是否實際分配 CPU 專家區分 A 與 A 加 CPU。`gpu_expert_percent` 是每段按原始路由權重 bytes 指定的**精確目標**，不含共享分支、路由器、對齊和重排。P3 先用原始成本決定專家鍵，再以實際布局驗硬體可行性。切點、卡序、精度、輸入及 KV 相同。即使顯存仍有空間也不自動多放。未指定比例的容量搜尋才依剩餘空間填入。

| 20+20 均勻配置 | 每層 GPU ID | 全模型 GPU／CPU 數 | 每段 CPU 數 | 應看到的工作 |
| --- | --- | ---: | ---: | --- |
| 100% 策略 A | [0,256) | 10,240／0 | 0 | 兩卡逐段執行，CPU 路由工作為 0 |
| 75% A 加 CPU | [0,192) | 7,680／2,560 | 1,280 | 每段至少一個 CPU 專家命中，且兩卡執行本地算子 |
| 50% A 加 CPU | [0,128) | 5,120／5,120 | 2,560 | 同上，另驗更大的主機權重與回傳壓力 |

- **配置。** 用整數交叉相乘核對每段 `100 × 已選原始 bytes = 百分比 × 該段原始總 bytes`。先用穩定排序及完整單位建表，再驗每段總量。明確鍵清單與比例同時存在時須相符。75% 組若只能每次移整層，在 20 層段可放 15 層，但不能宣稱每層均有 192 位。21 層段若只能放整層就無法精確達到 75%。不取整、不在另一段補足。明確要求均勻逐專家且無此粒度時報 `CAPABILITY`，容量不足報 `EXPERT_CAPACITY`，啟發式未找到解須另列搜尋範圍。
- **證明。** D6 對每段代表層分別送一列 `[0,1,2,3,4,5,6,192]`。均勻 75% 和 50% 預期每列 7 筆本卡加 1 筆 CPU，100% 是 8 筆本卡。另以 128、191 取代 192 驗證邊界。非連續清單改從實際所有權表挑鍵。記錄工作 ID、執行核心、輸入列、回傳和合併事件。CPU 讀檔、中轉、取樣或上傳權重不算 CPU 專家。
- **量測。** 固定路由測試只驗派送。V5 另以未改動的保留集量自然路由，某段沒有 CPU 命中就報 0，不能偽造負載。人為壓低顯存的配置壓力另跑，不能同時改變精度、專家清單及 KV 再歸因。

### N03 跨裝置的精度邊界

**相同精度要核對到哪一層。** 只在跨卡時把 FP32 殘差送成 FP16，20+20 會在第 20 層前捨入，21+19 則在第 21 層前捨入。兩組傳輸型別相同，仍可能選到不同專家。B5、D4、D6、V3、V5 依以下規則將「放置比較」與「精度路徑比較」分組。

1. 比較前固定 `cast_schedule`。以 `visit_id, tensor_role, producer, consumer` 指定邏輯位置，依序記錄來源型別、線上傳輸或儲存型別、還原型別、捨入、飽和、次正規數與非有限值處置。另記實際裝置、使用的算子及累加型別。表的摘要進入計畫、能力、快照及校準鍵。顯式選擇相衝時拒絕該比較。
2. 首選無損傳遞。若保留 FP16 交接，單一 P2 先按原切點驗證。跨切點的獨立比較組在兩路都於第 20、21 層入口按相同規則捨入一次。實際跨卡時傳已捨入的值，同卡也要做相同轉換，不重複捨入、不虛報傳輸。若原本每層都以 FP16 保存殘差，證明位元一致後可省去重複轉換。兩路的工作區、轉換時間和流量分別重新計費。
3. 層擁有者以同一份 FFN 輸入計算路由。共享與路由分支各自固定輸入規格。若遠端只收 FP16，先依共同規格產生所有路由專家都使用的輸入，包含全本卡組與策略 B。在傳輸前後核對相同列與位元，回傳的 `raw_per_slot` 保持 FP32。部分和另組驗證。只讓 CPU 收低精度輸入、對新切點才插入轉換，都不能列為純放置比較。
4. 每次轉型留 `cast_site_id, source_row, before, after, dtype, device, bytes` 的可比對證據。先查第一個不同的輸入，再比第八與第九名分差、原始 slot、專家表、合併結果及下一層。意外換算子、額外降精度或離散結果不同時撤銷相應證據，禁止用較低的 CPU 等待時間宣稱放置改善。

#### 第 20 層的可重現反例

2026-12-20，依[原始兩片清單](02-gguf.md)及[逐張量帳](../q8-placement.csv)，以 Windows x64、Python 3.12.10、NumPy 2.5.3 讀第一片第 20 層 12 個張量，共 82,457,088 bytes。各張量只取原始有效範圍，去掉名稱的 `blk.20.` 與 `.weight` 後按 ASCII 鍵排序。依序串接各自 32 bytes 的 SHA-256，再取 SHA-256，得到 `93cd99a71b2998918d3696027c9971495b155e43784d0272813bb2c2fc0b3d91`。使用[真實權重公式](08-verification.md#f08-真實權重的算子參考)和 [b11941 的層內順序](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp#L454-L494)。這是單列、零歷史、合成殘差的 CPU 算術檢查。

- 取 `f(i)=((37i+11) mod 127−63)/64`。按 `i=2048h+j` 還原四路。先用 f 作對照，全部可精確表示為 FP16。再用刻意挑選的近分輸入 `x[i]=(64513×f(i)+1023×f((i−37) mod 8192))/65536`。
- 只改該層入口。原值和經 FP16 最近偶數捨入再還原的值，各跑注意力前 HC、GDN、殘差注入、FFN 前 HC 及 router。兩組 HC 各讀 norm、down_inject、up。另讀 `attn_qkv_gate, ssm_conv1d, ssm_beta_alpha, ssm_norm, ssm_out, ffn_gate_inp`。舊矩陣為零，衰減後仍為零。分別以 FP32、FP64 重算。
- 對照 f 的兩路一致。對 x，前七名均為 `74,127,68,56,22,202,238`。下表的差是第八與第九名 softmax 機率之差，均非同分。按均勻 50% 配置計算列的指派數。

| 入口 | 第八／九名 | FP32 分差約 | FP64 分差約 | 本卡／CPU 筆數 |
| --- | --- | ---: | ---: | ---: |
| 原值 | 18／191 | 1.211 × 10⁻⁷ | 1.209 × 10⁻⁷ | 6／2 |
| FP16 往返 | 191／18 | 2.165 × 10⁻⁷ | 2.162 × 10⁻⁷ | 5／3 |

驗收再讓兩邊都做相同捨入，應回到同一組 ID。只轉一邊時首差應在入口，不能以容差豁免錯選。這項測例未執行上游 20 層、專家矩陣或雙卡推論，不能推估自然路由頻率。

## 3. 路由與合併的數值契約

本機模型每列輸入 x 為寬 2,048 的 FFN 輸入，與跨層的四路殘差分開。依 [Qwen4 FFN 圖](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp#L1110-L1154)與 [MoE 權重計算](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-graph.cpp#L2090-L2200)建立參考，包含選取後正規化與獨立的共享閘門。

```text
logits = router(x)
p = softmax_fp32(logits − max(logits))
top_k = 8
ids = first top_k by descending p, then ascending expert_id
denom = sum(p[ids[s]] for s in [0, top_k))
w[s] = model_scale × p[ids[s]] / denom           for s in [0, top_k)
F(e,x) = down_e(SiLU(gate_e(x)) ⊙ up_e(x))
routed = sum in slot order of w[s] × F(ids[s],x)
result = routed + sigmoid(shared_gate(x)) × F(shared,x)
```

- 路由器只運算一次。參考計算使用 FP32，未啟用縮放時取 1。驗證 256 個有效分數、8 個相異且合法的 ID、非零有限分母及有限權重。共享閘門只作用一次，不參與路由正規化。
- 同分取較小 ID 是 LayerFerry 的可重現參考規則。測後端時另記第 8、9 名分差與選取集合，不能假定不同 kernel 的同分排序一致。輸出有非有限值時報 `NUMERIC` 並標出第一個錯誤層和列。
- 嚴格路徑回傳 `raw_per_slot`，擁有者按 slot 0–7 順序用 FP32 加權再加共享結果。優化路徑可回傳 `weighted_per_row` 和涵蓋的位元遮罩，遠端先按 slot 加權，擁有者只加各裝置部分和。禁止依目的地重新正規化。每個批次明示種類，不可把部分和再乘一次權重。優化路徑須另通過誤差驗收。

### F02 路由分母與同分規則

D2 從 256 個有限 router logits 開始，令 ID 0 到 8 共九位為 0、其餘為 −1，倍率 1。首八名必為 0–7，正規化後每位 1/8，權重和為 1。令分量為 `expert_id+1`，共享貢獻為 1，合計應為 5.5。分母僅用七項卻累加八項會得到 `43/7`，錯選 1–8 則為 6.5。再以倍率 2 重跑，路由和應為 9、共享仍為 1，總和 10。

D4 先排除非有限值、重複 ID、分母異常，再比對原始 slot、ID 與權重和。記錄第八、九名機率與分差。若後端同分時選擇不同集合，保留作差異分析，該次離散比對失敗。[真實 Q8 對照](08-verification.md#f08-真實權重的算子參考)的連續值容差不豁免選錯專家。

## 4. 每層派送演算法

```text
check ticket, plan, visit, input_map, source_map and cancellation
compute routes on layer_owner
for each (compact_row, slot) in original order:
    row = input_map[source_map[compact_row]]
    expert_id = routes[compact_row, slot].expert_id
    d = placement[physical_layer_id, expert_id].compute
    count[d, expert_id] += 1
    remember (ticket_id, visit_id, row) once per destination
exclusive_scan counts within each destination
stable_scatter assignments with inverse (ticket_id, visit_id, row, slot) and compact input index
reserve all buffer and queue credits or split by rows
launch local experts, shared branch and destination transfers
await every required CPU task, copy and device event
verify masks, identities, shapes and values
merge on layer_owner and signal completion
```

對 N 列建立 8N 筆工作。用計數、前綴和、穩定填入三步分組，同一專家的列順序不變。分組時間與索引空間為 `O(8N + D×256)`，D 為目的地數，另計向量與工作區。512 列有 4,096 筆工作，單 token 有 8 筆。估算最壞狀況時容許所有列都要送到同一遠端，不能用平均命中率縮小緩衝。

依 N03 固定專家輸入。若 512 列都需送 CPU，一份 FP16 輸入為 2,097,152 bytes。若所有路由均由 CPU 處理，嚴格路徑未拆批時，單份 FP32 結果最多 `512×8×2048×4 = 33,554,432` bytes。改為每列部分和則最多 4,194,304 bytes。主機與 GPU 各有副本時要分池計費。整個請求的累計工作量可用[共用案例](01-modules.md)核對。

1. **保留資源**。依裝置 ID 與池 ID 固定順序一次取得所有額度。有一項不足就全數歸還，從最早列開始縮小子批次或排隊。只剩一列仍超過池上限時報 `BUDGET`。等待端不得占住工作者需要的佇列或鎖。子批次共用原 ticket，在整層完成前不得發布部分狀態。
2. **本地運算**。prefill 將同一專家的多列交給分組矩陣乘法，decode 優先採用已校準的小批次或矩陣向量運算。共享與路由分支可共用唯讀來源。轉型規格不同就另列各自的輸入暫存，沒有命中的目的地不派空工作。相同來源列到同一目的地只傳一次。
3. **CPU 路徑**。擁有者打包後，等裝置至主機的拷貝完成才喚醒工作池。每組由一個工作項負責，若內部分片則各自寫不重疊的輸出並等待全部分片。禁止同時開外層工作池和無限制的內層 BLAS 執行緒。完成後將結果傳回擁有者才可歸還固定頁。
4. **跨卡路徑**。對本機兩個方向均無 peer access 的快照，輸入與輸出各走「來源 GPU → 主機固定頁 → 目的 GPU」。每段有獨立完成事件和 bytes。重測後依[非對稱傳輸路徑](07-runtime.md#f12-非對稱傳輸路徑)逐方向選路，另列結果。跨卡專家傳輸與跨層殘差分開統計。
5. **完成與取消**。事件回來時核對 ticket、層、計畫和位元遮罩。重複、遺漏或異常結果禁止提交。取消、逾時或任一分支失敗時停止受影響 ticket 的新派送，合批依[合批的故障範圍](07-runtime.md#f18-合批的故障範圍)判定，記下首因，排空已提交的工作再[中止步驟](05-context.md)。舊 epoch 的事件只能釋放自己持有的租約。無法排空的工作者與記憶體隔離，不交下一個請求。

### CPU 拓撲與時間校準

本機有兩個 CPU 封裝、36 個實體核心、72 個邏輯處理器。依 [Windows 處理器群組](https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups)和[本機拓撲](../qwen4-workstation.md)建立 `(group, logical_id, core, package, numa_node)` 表。64+8 的群組界線不能用來代表 36+36 的封裝界線。先每個實體核心一個工作者，分別測單封裝、雙封裝、啟用 SMT。按權重實際落點優先交本地工作者，跨節點取件須記錄來源和目的節點。

對 1、2、4、8、16 至 C 的倍增列數及實際尾批，分開校準排隊、打包、傳輸、算子、合併與並行干擾。分支時間從同一個輸入就緒點量到該分支結果可讀，含等待。層耗時看最慢分支再加合併及不可重疊的前置工作。不能把可能重疊的時間直接相加。

**後續動態換入實驗**只在固定放置通過後啟用。可在 prefill 的批次邊界比較 CPU 本地運算與上傳權重後 GPU 運算。後者需計入騰出空位、實際上傳、重排、佇列和被換出專家的再載入成本。缺少同負載樣本、沒有空間或預估收益不超過量測波動時保持靜態。更換必須等舊使用者歸零，發布新對照表代次後才接下一批。此實驗需獨立計畫及回復策略，首版關閉。

### 預測、真正路由與換入完成要分開

Strata 的[下一層預測](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/program/generate.cpp#L12615-L12632)可以只統計，也可能用來預熱檔案或填入備用槽。[取用備用槽](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/core/expert_source.cpp#L7547-L7585)要檢查完成事件，特定分支會傳回尚須等待的事件。另有[提示串流開關](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/prefill/prefill.cpp#L5501-L5517)，在[路由發布](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/prefill/prefill.cpp#L7322-L7327)後可略過尚未送出且不需使用的部分複製。這三個時間點定義不同，不能合併成一個命中率。

E4 在靜態表通過後可依序比較關閉預測、只評估預測、預熱來源、換入備用槽。每組都從相同空快取或相同快照重放。預測不得改變真正的 top-k、權重、合併順序或取樣。

1. 按 `request, epoch, visit_id, step, plan_id` 比對真正需要的非本地鍵集合 U 和預測集合 P。報 `|P∩U|/|P|`、`|P∩U|/|U|`、派送前已完成的交集數、太晚完成數和未使用 bytes。分母為零填不適用。按專家鍵和路由列數分開統計。命中後仍需等傳輸的時間不可扣掉。
2. 已配置的計算者在本步派送前選定。若換入未完成，沿用合法的原計算者，或在計畫允許時把該完成事件列為必要相依，後者須記等待。不能發兩份計算再取先完成的一份。預測錯誤只能取消尚未送出且無其他讀者的工作。
3. 備用槽檢查 `allocation_id, generation, source_key, copy_done, last_reader`。D4／D5 注入預測全錯、命中但晚到、重用舊位址和取消時在途回傳。只允許有效代次回填。快取額度和最慢層等待都計入與靜態表的比較。

例設 U 為 {2, 5, 9}，P 為 {2, 5, 7, 8}。預測正確比例為 2/4，需求覆蓋為 2/3。若僅 2 在派送前就緒，無等待覆蓋只剩 1/3。即使 5 之後抵達也不能將該步改記成無等待。

## 5. 可手算的兩列測例

固定單層路由，不使用真實模型權重。CPU 負責 ID 2、5、9，其餘在擁有者。每個 slot 的權重為 1/8，令每位專家的單一輸出分量為 `expert_id + 1`。共享分量 2，閘門輸入 0，貢獻為 1。

| 列 | 路由 ID | CPU 加權分量 | GPU 加權分量 | 加共享後 |
| --- | --- | ---: | ---: | ---: |
| 0 | 0、1、2、3、4、5、6、7 | (3+6)/8 = 1.125 | 27/8 = 3.375 | 5.5 |
| 1 | 4、5、6、7、8、9、10、11 | (6+10)/8 = 2 | 52/8 = 6.5 | 9.5 |

CPU 的三組列數為 1、2、1，GPU 處理 12/16 筆，兩列都要等 CPU。這能檢查「75% 路由在 GPU」與「多少列要等 CPU」兩個指標。若向量寬 2,048，FP16 輸入合計 `2×2048×2 = 8,192` bytes。嚴格回傳四份 FP32 結果要 32,768 bytes，改為兩份 FP32 部分和要 16,384 bytes。另計路由及事件資料。三位 CPU 專家的權重上傳量應為 0。

**非等權反例。** D2 另用第一列，依原始 slot 給 `[8,7,6,5,4,3,2,1]/36`。CPU 加權分量 `(3×6 + 6×3)/36 = 1`，GPU 為 `84/36`，加共享後應為 `13/3`。故意只交換 slot 0、7 的權重得到 `205/36`。原本全為 1/8 的案例抓不到這個錯誤。再交換 CPU 與 GPU 的完成順序、把兩個 CPU 工作拆開、分別使用兩種回傳格式，正確結果均須保持在容差內。

## 6. 調度驗收

| 編號 | 測試 | 判準 |
| --- | --- | --- |
| D1 | 建表後刪一鍵、加一重複鍵、缺少 down 視圖 | 在載入前拒絕並定位鍵，正常表每鍵僅一個計算者 |
| D2 | 兩列測例、交換完成順序、打散成單列 | 嚴格模式逐項相同，優化模式通過固定容差。遮罩無重複、傳輸量符合上表 |
| D3 | 全本地、全 CPU、同專家跨列、CPU 與輔助卡同時參與 | 對 Qwen4 每層實際 FFN 輸入 N 列恰有 8N 路由與 N 個共享結果，末層裁列依[輸出映射](01-modules.md)核對。空目的地無傳輸，B 兩方向可追溯 |
| D4 | 路由同分、越界、重複 ID、NaN、遲到及重複事件 | 另查近分與跨卡轉型。同分必須符合參考規則，差異留證且不通過。非法結果不得提交，舊事件不污染新請求 |
| D5 | 固定頁不足、CPU 工作失敗、傳輸中取消、緩衝重用 | 有界拆批或返回錯誤，不死鎖，不讀寫已釋放緩衝，不重送已完成的工作 |
| D6 | E4 以相同輸入比較 100%、75%、50% | 分階段列出逐裝置工作數、實際路由占比、等待 CPU 的列與層占比、傳輸 bytes、時間及峰值。100% 要求 CPU 路由為零，P3 混合組以固定測例證明兩卡與 CPU 實際計算 |

驗收保留每層首個差異的列、slot、權重、計算者及最大絕對與相對誤差。小模型 FP32 採 `abs(actual−ref) ≤ 1e−5 + 1e−5×abs(ref)`。量化路徑依[總體驗收](../architecture.md)在獨立校準集固定容差。缺少內部量測時標記未驗證，不把派送意圖當作實際計算。
