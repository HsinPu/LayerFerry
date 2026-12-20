# 03　記憶體預算與自動配置

[模組契約](01-modules.md) · [張量來源](02-gguf.md) · [專家選擇](04-experts.md) · [狀態頁](05-context.md)

先依[第 06 章的模型分配規則](06-model-placement.md)為各權重指定來源、常駐位置與計算者，再用本章檢查每個資源池。規劃器回答兩個問題。候選配置能否在載入、提示處理、生成和回收期間都符合限制？通過限制後，哪個候選最適合目標負載？容量和速度分開評分。缺少速度資料時只給容量建議。

## 1. 輸入、輸出與單位

| 輸入 | 必要欄位 |
| --- | --- |
| `ModelSpec` | 每個實體張量區段與邏輯視圖、層型、可拆的最小單位、輸入頭、輸出頭、PLE 及選用草稿 |
| `HardwareSnapshot` | 裝置穩定 ID、CUDA 剩餘量、DXGI 預算與用量、主機可用 RAM、提交額度、固定頁限制、雙向傳輸能力、來源磁碟、讀取對齊及校準資料 |
| `BackendCaps` | 支援的切點粒度、算子與運算型別、是否複製權重、預分配方式、各池對齊、狀態 bytes、各階段暫存上限 |
| `RunSpec` | 允許的卡序、切點、位置上限 T、槽數 S、分塊長度 C、KV 政策、CPU 專家許可、查表模式及快取上限、每卡與主機保留量、工作負載目標 |

每個候選輸出 `PlanReport`，包含 `candidate_id, status, constraints, pools, allocations, failures, score, evidence`。狀態為 `rejected`（至少一項硬限制失敗）、`estimate_only`（仍缺必要資訊）或 `feasible`（所有所需成本有上界且通過）。只有 feasible 可產生待複查的 `PlacementPlan`。缺校準時間可以依容量排序，缺必要記憶體成本則不能把未知值當成 0。

每筆配置含 `allocation_id, source, owner, pool, offset, size_bytes, alignment, lifetime, alias_of`。裝置代碼須可對應到實際 GPU，CPU 配置附 NUMA 節點或 unknown。所有 bytes 計算使用整數，含負餘額的比較不得無號下溢。顯示才除以 2³⁰。

## 2. 各資源池獨立檢查

取得 CUDA context、必要函式庫與工作者的基線後再拍快照。若採啟動前快照，這些成本仍須放入候選。以下 `app_cap` 是本程序可用的總上限，`app_used` 為其中已經分配的部分。

```text
dxgi_free[d] = max(0, Budget[d] − CurrentUsage[d])
app_free[d]  = max(0, app_cap[d] − app_used[d])
gpu_budget[d] = min(cuda_free[d], dxgi_free[d], app_free[d]) − reserve[d]
ram_budget = physical_available − host_reserve
commit_budget = commit_limit − commit_used − commit_reserve
pin_budget = pinned_cap − pinned_live
```

- 未指定應用程式上限才可省略 app_free。支援 DXGI 的 Windows 裝置按同一張卡的本機記憶體區段查詢，依裝置 LUID 核對 CUDA 與 DXGI 對應。查詢失敗必須區分「平台不適用」與「必要資訊缺失」。任何預算小於零即拒絕。[CUDA 記憶體查詢](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html)和 [DXGI 預算](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info)
- RAM 實體工作集、系統提交額度及固定頁用量是三個限制。同一筆固定頁分配記入各適用限制，但在 RAM 合計只加一次。若指定 NUMA 節點另檢查節點餘量及實際落點。檔案映射分開列出虛擬範圍、預估工作集與私有提交量。
- Qwen4 PLE 預設留在硬碟，RAM 按列快取、I/O、描述及上傳緩衝計費，投影與歷史跟隨消費卡。僅預載整表時將 21,760,487,424 bytes 全部計入主機工作集。映射時另驗工作集上界，無法證明時以整表保守估算或標示資訊不足。若後端另保存全部專家或把來源轉成新格式，按實體副本計費，不可假設啟用 mmap 即無 RAM 成本。
- 磁碟分開列來源檔長度、額外空間及讀取要求。既存檔案不再從可用空間扣一次。若需另產生打包檔，先驗 `disk_free − disk_reserve ≥ peak_new_files`，包含暫存及新舊版本共存。共用案例直接使用原兩片，新增權重檔需求為 0。
- 只有 [雙向 peer 能力與實測](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html)允許時才用對應的直接傳輸路徑。其餘走主機中轉。PCIe 代數和連線寬度不能代替傳輸時間。

### 以卡序和實際角色比對

[兩段式方案 A](../architecture.md)的 GPU A 代表首段、GPU B 代表末段。記錄 `stage_index, device_uuid, cuda_ordinal, layer_range, owns_embedding, owns_output`，讓相同卡序可從當次實例還原。[Strata 的 GPU 角色](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/gpu_roles.py#L1-L12)在分層模式以 `[helper, …, main]` 送入引擎，Main 持有輸出頭。比較前從實際啟動紀錄對應各段，不能把編號 0、第一段和 Main 視為同義。策略 B 的主幹卡是另一個角色，須另外驗證。

B5 要固定兩張卡的預算快照，在兩種卡序各做一次 20+20 與 21+19。反轉時重查雙向傳輸、詞嵌入、末層工作區與輸出頭的歸屬。只交換顯示名稱、重用舊鏈路或仍在原卡建立輸出緩衝，一律視為不同配置。

### 成本帳

| 類別 | 必算內容 | 何時同時存在 |
| --- | --- | --- |
| 固定權重 | embedding、輸出頭、每層非路由張量、共享專家、PLE 投影、後端重排與實際草稿副本 | 從載入到模型排空 |
| 外部查表 | 原始檔、列快取、在途區塊、片段索引、固定頁、消費卡原始列及解碼結果 | 載入時有驗證暫存，執行時當前批與預取可共存。查表傳輸在此計一次 |
| 路由專家 | GPU 與 CPU 計算位置、來源保留、完整副本或打包副本 | 首版載入後固定 |
| 序列狀態 | KV、索引、GDN、PLE、token 歷史、頁表、狀態副本、寫入中的新頁與檢查點 | 依槽數與恢復策略計費 |
| 工作區 | CUDA graph、算子暫存、路由表、歸併結果、logits、反量化及必要重排 | 列出各階段同時執行的工作 |
| 傳輸 | 每方向裝置暫存、主機固定頁、跨卡殘差、CPU 專家輸入輸出、KV 讀取與寫回 | 依最大在途數、區塊和同步方式 |
| 瞬間峰值 | 來源與目標格式共存、重新配置舊新池共存、恢復狀態切換 | 載入、恢復、重排、取消與清理 |

同一父張量的零拷貝視圖只計一次。別名需驗證區間確實落在該分配內。不同實體複本均要計入。對每個池以半開生命週期建立配置與釋放事件，先對齊起點，再加大小，記錄填充與被保留的 arena 空間。只有在最後讀取完成事件發生後才可重用位址。若無法證明工作互斥，按同時存活保守計算。每池的峰值取整段排程最高水位，不能僅比較常駐總和。

## 3. 容量試算與實際配置的差異

[390 組資料](../q8-splits.csv)保留既有簡化公式，用作回歸測例。令 A、G 是各卡的 QSA、GDN 層數，W 是該卡完整原編碼權重。R 為 GPU KV 位置數。

```text
static_gpu = W + A × (1056 × R + 128 × T) + G × 2097152
static_host_kv = 10 × 1056 × (T − R)
```

可執行計畫改用後端回報的布局及[完整狀態帳](05-context.md)。在下列設計測例中每頁 256 個位置，索引保留完整長度，T=4224、C=512、S=1，分層 K=20。每卡 5 個 QSA、15 個 GDN。4,224 位置需要 17 頁，實際保留 4,352 個槽位，最後 128 個空位不增加模型可用長度。

| 單位為 bytes | GPU A | GPU B |
| --- | ---: | ---: |
| 原編碼非路由權重 | 2,306,443,520 | 2,268,825,856 |
| 5,120 位路由專家 | 17,112,760,320 | 17,112,760,320 |
| KV 與索引，5 × 17 × (270336 + 32768) | 25,763,840 | 25,763,840 |
| GDN 矩陣與卷積，15 × 2195456 | 32,931,840 | 32,931,840 |
| PLE 卷積歷史 | 294,912 | 0 |
| QSA 尾端、備用列與位置，5 × 2052 | 10,260 | 10,260 |
| 權重與狀態小計 | 19,478,204,692 | 19,440,292,116 |
| PLE 讀入 Q8_0 列與 FP32 解碼區 | 5,308,416 | 0 |
| 加入已知查表緩衝的小計 | 19,483,513,108 | 19,440,292,116 |
| 假設各有 20 GiB 可分配，扣完小計的餘額 | 1,991,323,372 | 2,034,544,364 |

這個例子只能標為 `estimate_only`。還須計入對齊、頁表、寫入副本、工作區、檔案轉換、輸出與傳輸等實際成本。假設交接四路 FP16 殘差，每塊 `512×4×2048×2 = 8,388,608` bytes，兩個主機中轉緩衝合計 16,777,216 bytes。另算裝置端尚未計入的緩衝，不把兩段傳輸流量再加成常駐容量。

### 把精度、算子及輸出實體化

對照[Strata 的量化派送](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/quant/dispatch.cpp#L15-L35)及[階段預留](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/program/stage_reserve.hpp#L1-L11)。`Backend.layout` 每個算子至少回傳 `op, device, phase, shape_range, file_type, resident_type, activation_type, accumulation_type, kernel, alignment, scratch_upper_bytes, conversion_peak_bytes, capture_bytes`。CPU 帶所需指令集，GPU 帶計算架構。未支援的組合拒絕。實體成本缺上界時只試算。精度變動、額外 CPU 回退或新增副本都要重建計畫再比數值。

| 首輪組合 | 要分開量的成本 | 驗收失敗例 |
| --- | --- | --- |
| SM 7.5 的 Q8_0 嵌入、專家與輸出頭 | 原生區塊、重排後常駐、反量化暫存、解碼與 prefill 的不同算子 | 有矩陣向量算子，缺同格式的批次算子 |
| BF16 主幹與共享專家 | 原型別、轉 FP16、轉 FP32 各自建計畫，按最後讀取事件計來源與目標共存 | 只按 GGUF 計價或 FP16 溢位 |
| 路由、歸併、正規化及 GDN | 分開記權重、累加、持久狀態及跨卡邊界型別 | 以 FP16 殘差取代 FP32 循環狀態 |
| 最後輸出 | 依[實際輸出列](01-modules.md)預留 GPU 與主機各自的 logits、遮罩及拷貝期間共存量 | 只預留一列卻在裝置建立全塊結果 |

本機主網路的 BF16 權重共 3,213,885,440 bytes。K=20 時 A、B 分別占 1,627,914,240 與 1,585,971,200 bytes。假設所有 BF16 權重改以 FP32 常駐、原副本已釋放，其餘仍採本章與第 05 章的受控布局，餘額如下。這是壓力情境，未證明此轉換是必要的。

| 總位置，GPU KV | A 餘額 bytes | B 餘額 bytes | 主層權重全放 GPU 時尚未超支的切點 |
| --- | ---: | ---: | --- |
| 4,224，完整 | 363,409,132 | 448,573,164 | 20 |
| 131,072，完整 | −386,773,268 | −301,609,236 | 無 |
| 131,072，32K | 132,271,852 | 217,435,884 | 20 |
| 1,048,576，32K | −454,930,708 | −369,766,676 | 無 |

重算時用[逐張量帳](../q8-placement.csv)，排除 PLE 表和 MTP，按切點加總 BF16 原始大小後從原編碼餘額扣除。切點 21 的 4,224 位置首卡已超支 664,970,260 bytes。即使採切點 20，若末卡另保留 `512 × 248320 × 4 = 508,559,360` bytes 的整塊 FP32 logits，也超支 59,986,196 bytes。單列為 993,280 bytes。所有餘額仍未扣齊其他工作區。

[布局敏感度表](../q8-layout-sensitivity.csv)彙整 20 種條件，每種枚舉 39 個切點，共 780 個候選。固定每卡可用 20 GiB、單槽、C=512、原始兩片、停用 MTP 及 `old_pages`。`original` 保留 BF16，`expanded_F32` 按前述壓力情境換算。每個切點均依本章第 3 節的逐卡小計重算，QSA、GDN 與 PLE 跟隨相應實體層。此表未另加整層 KV 暫存、全塊 logits 及其他未知成本，與原始 390 組簡化試算分開使用。

`all_gpu_candidate_cuts` 只列兩卡餘額均非負的切點，空欄表示沒有。`best_cut_by_min_spare` 最大化較小的逐卡餘額，同分取最小切點，即使所有候選都超額也列出最接近者。`cut20_*` 和 `cut21_*` 直接列出兩卡餘額，`host_kv_bytes` 只含外移舊頁。負值是缺口。B2 保留舊簡化公式，B3 再以這份表檢查分頁和精度的影響。正餘額不能當作載入成功。

## 4. 搜尋與放置演算法

首先區分硬限制與可調整項。裝置白名單、模型、量化、上下文上限、槽數、保留量、強制切點及禁止外移等都不可自動放寬。單卡為一段，雙卡的 K 代表第二張卡接手的第一層。只在明確允許時才枚舉反向卡序、其他 KV 常駐量及 CPU 參與。P2 固定切點比較與自動搜尋分開報告。

```text
for order, cut, kv_policy, chunk, weights in allowed_candidates(run, caps):
    parts = contiguous_ranges(order, cut)
    candidate = assemble(parts, kv_policy, chunk, weights, run, caps)
    layout = backend.layout(model, candidate)
    reject incompatible geometry, transport, precision or layout
    reserve fixed weights, external table caches, state, scratch and bounded transfers
    for each part:
        capacity = minimum remaining device bytes while experts are live
        place complete expert units within capacity and policy
        assign permitted overflow to CPU, otherwise reject
    update candidate with expert placements and query layout again
    rebuild actual lifetimes including host copies and all staging
    verify coverage, unique execution owners and every pool peak
    record rejection, incomplete evidence or feasible plan
choose by score among feasible plans only
```

配置專家前先預留與路由無關的成本，以及所允許策略的最壞暫存上界。若第二次成本查詢發現專家打包或派送需要更多空間，先改用可證明的上界重算一次，仍不符合就拒絕該候選。無法取得上界則標記 `estimate_only`。不得在未驗算的大小與數量之間無限反覆調整。

1. **列舉**。40 層雙卡對每個卡序有 39 個切點。首卡持 embedding，末卡持輸出頭。狀態與層同卡，主機外移例外。明確固定 C 時只測該值，調校時可比較 256、512、1024、2048、4096。小於 C 的輸入照實際長度執行。完整 KV 與 32K 常駐在 T ≤ 32768 時去重。
2. **分配專家**。採實際布局的最小可搬單位。若三矩陣可以個別擷取但必須一起計算，將三段對齊後的實體用量合計為一個單位。等大時每卡最多 `min(該段專家數, floor(剩餘 bytes / 單位 bytes))` 位。以 1 GiB、無填充的本機 Q8 為例可放 321 位，餘 851,968 bytes。整層配置後端須改用每層實體用量，不能套用逐專家數量。
3. **選擇內容**。採[專家排序規則](04-experts.md)。若單位不等大，按預估節省時間除以實體成本排序，依穩定順序放入能容納的單位。這是啟發式，失敗只表示此配置未找到解。若 CPU 或 RAM 也有硬上限，另測按釋放主機 bytes 優先的順序，不能直接宣稱硬體無解。
4. **複核**。建立精確的逐池帳，將 CPU 工作池、重排與傳輸成本加回。若暫存隨路由分布改變，需採可證明上界或固定批次拆分。不能拿校準集的平均命中率當記憶體保證。容量不足需附 `pool, phase, required, available, deficit`。若全部方案被拒，回報最接近的候選與每一個超支池。
5. **限制搜尋量**。線性累加非路由權重與各層種類的前綴和，常數時間取得切點兩側總量。以固定成本先排除不可行候選。Q8 的 10,240 位專家可預先排序，依層區間篩選。無須遍歷所有專家子集合。第一輪不自動搜尋任意多卡拓撲。

### 先證明每段都能啟動

[分層規則](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/program/split_rules.hpp#L1-L18)會考慮過小的卡段，[提示借用規則](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/prefill/loan_rules.hpp#L1-L14)還區分實際列數與向上對齊的容量。LayerFerry 不套用固定最少層數。每張卡回報支援的實際列數區間、對齊後大小、每種路徑最少暫存和不可借出容量。選全段交集，同時驗證單列、完整塊與可能的尾塊。即使 K 的穩態權重最均衡，只要其中一段無法建立合法工作區就淘汰。

同一次請求固定專家位置。P2／P3 預設不從活躍專家槽借用空間。僅能重用已證明不重疊的空閒區。未來允許借槽時，依[資源租約](07-runtime.md)在借出前凍結對照表，先驗回補來源、同時存活量與可恢復性。禁止未經允許把 GPU 工作改交 CPU。若借用導致運算者改變，另列實驗，不能計為只改 KV 常駐量。

### 選擇順序

僅在相同工作負載、輸出長度、精度和功能下比較。沒有完整計時資料時，先選較少需移出裝置的權重與 KV 總 bytes，再最大化最小顯存餘額，最後按裝置 ID、K、策略名稱及 C 固定排序。此時報告 `score_basis=capacity`，不可標示最快。

完整校準後以單序列的關鍵路徑為準。批次內可並行的 CPU、GPU 工作取實測完成時間，交接、前後依賴和合併需計入。首版不假設兩個相依的卡段能同時完成同一 token。

```text
interaction_ns = first_token_ns + max(0, output_tokens − 1) × mean_decode_interval_ns
score_ns = sum(workload_weight[i] × interaction_ns[i])
```

工作負載權重為非負、總和為 1，預設繁中問答、程式碼、長文件各三分之一。若有延遲上限先篩選，再依 score_ns 由小到大，同分時沿用容量規則。不能混用部分候選的實測與其他候選的缺值。速度結論另依[研究協定](../research.md)做交錯測量，模型推估只能決定先測哪一組。

## 5. 載入、降級與失敗恢復

1. 重取預算，檢查裝置 ID、驅動、後端、模型、布局與計畫一致。對每個池只扣尚未分配的項目，禁止把已反映於 `cuda_free` 的成本再扣一次。
2. 依賴順序先配置必要狀態、傳輸和工作區，再分塊載入權重。每次取得資源即登記逆向清理動作，保留前一階段的存活量。需要額外載入暫存時與目標區同時列帳。
3. 實際配置必須符合固定限制，記錄每卡層區間、專家位置、峰值和偏差。managed 若只能提供層比例就標記實際分工未知。不得把期望配置複製成實際結果。
4. 發生資源競爭或 OOM 時先停派、排空、清理，再重新取樣。自動模式可重新規劃一次，須排除已失敗組合，所有硬限制保持不變。固定模式直接回報失敗。不可無限重試、偷偷減少 T 或改成更低精度。
5. 執行中若工作區超出已承諾上界，終止該步並註記成本資料失效。只在請求邊界更換計畫，舊快照須驗證相容或以 token 重放。

## 6. 規劃器驗收

| 編號 | 測試 | 判準 |
| --- | --- | --- |
| B1 | [逐層帳](../q8-layers.csv)與全部 390 個靜態案例 | 兩卡 bytes、主機外移量和較小餘額逐列完全相同。每種配置的最佳最小餘額均在 K=20 |
| B2 | 每卡 22 GiB 保留 2 GiB，只套簡化公式 | 128K 完整 KV 通過 K=19、20、21。256K 只通過 20。512K、1M 均無切點。1M 外移至僅剩 32K 常駐又有 19、20、21 |
| B3 | P2 案例、缺工作區上界、轉換增加一份副本 | 重現已知小計，未取得上界只能試算。補成本後重新驗證，不能沿用靜態結論 |
| B4 | GPU A 差 1 byte、GPU B 尚有剩餘，另測 RAM 足但固定頁不足 | 分別拒絕超支的池，不能用其他池餘額抵銷 |
| B5 | 同快照重跑、交換卡序、只允許整層、無 peer access | 同輸入同計畫。交換後頭尾和狀態跟著擁有者，整層不拆，主機中轉如實列帳 |
| B6 | 載入途中預算縮減、第二張卡失敗 | 排空後所有池回到基線或記錄無法回收的後端成本。固定模式不重試，自動模式至多一次 |
