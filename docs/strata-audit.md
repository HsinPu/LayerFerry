# Strata 逐模組原始碼對照

2026-12-20 · [LayerFerry 架構](architecture.md) · [模組與路徑規則 CSV](strata-modules.csv) · [實驗矩陣](research.md)

**首要風險是放置計畫和引擎真正執行的路徑可能不同。** 第一個雙卡案例要能證明哪個程式負責推論、查表時讀了哪些資料、哪張卡執行哪一層、主機和裝置各保留了什麼。以下結論用於設計，還沒有完成後端驗收。

## 先解決哪些問題

| 順序 | 從原始碼得到的限制 | 補進 LayerFerry 的決策 | 如果無法驗證 |
| --- | --- | --- | --- |
| P0 入口 | ST32、43、59、60。獨立 q4lite 仍有原始碼，但[套件開關](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/tools/packaging/package_engine.py#L179-L183)與[控制層](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/qwen4_family.py#L254-L267)另有選擇規則 | [第 02 章](design/02-gguf.md)記錄原始 GGUF、衍生檔與模板。[第 07 章](design/07-runtime.md)分開比對要求值、解析結果、實際載入元件與執行事件 | 只列外部觀測，可執行檔名稱或舊設定不足以辨識路徑 |
| P0 磁碟 | ST08、09、24、32、52。按列讀取、映射和開機預載可能同時存在 | [第 06 章](design/06-model-placement.md)要求在實際查表處替代原始 gather，追蹤 16 列的順序、缺頁、保活與原表副本 | 後端仍配置完整表或無法觀測時，不通過受控磁碟方案 |
| P0 容量 | ST03、10、18、23、26、30、31、44。卡序、精度轉換、暫存與首輪捕捉會改變峰值 | [第 03 章](design/03-placement.md)逐卡按階段驗算。雙卡各假設可用 20 GiB 時，單加一層 1M KV 暫存就可能讓較緊張一張只剩約 63 MiB，詳見[反例](design/05-context.md) | 缺少上界只輸出估算，不能據此承諾可載入或可用長度 |
| P1 數值 | ST15、27、28、29、35、36。形狀相容仍可能選錯層、頭、歷史或路由規則 | [第 01 章](design/01-modules.md)固定輸出列與取樣。[第 08 章](design/08-verification.md)提供獨立小模型、六種故障和[52 列參考值](p1-reference.csv) | 記錄第一個偏差，先找出計算差異再比較速度 |
| P2–P3 雙卡 | ST12、16、17、25、53。可開啟通道、資料正確和可加速要分別驗證 | [第 04 章](design/04-experts.md)按實際擁有者反查每個專家。雙向驗資料後，量主機中轉、CPU 計算和 GPU 讀主機的差異 | 只能確認啟動分層時，不宣稱雙卡並行或命中率 |
| P4 長文 | ST19、20、21、26、31。舊頁外移、全量鏡像及逐塊重搬前綴有不同成本 | [第 05 章](design/05-context.md)分開算儲存、傳輸與回復峰值。依[第 08 章](design/08-verification.md)報告設定上限、能完成的長度和符合品質時間門檻的長度 | 不以服務回報的 1M 直接推定可用 |
| 全程與 P5 | ST11、22、40、48、55、56。取消、卡住、圖重播與程序重啟都會跨越原請求的生命週期 | [第 07 章](design/07-runtime.md)先驗單序列的入場、資源歸還、交付序號和故障隔離。服務化再驗佇列和多槽 | 無法確認排空時隔離實例。不能取回的輸出不自動重送 |

## 查核範圍與版本

- 上游採 [Niko1221/Strata v0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35)。本次取得的 `main` 與附註標籤剝離後均為 [`1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`](https://github.com/Niko1221/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2)，Git tree 為 `5eae2a2e056511db897af5e7635764c3b04bcfb0`。下表原始碼連結固定在這次提交。
- 歷史比較採 [v0.2.28 的提交](https://github.com/Niko1221/Strata/tree/e654c31512de7dce66cd767c210ffb28d8e26fb9)，共 8,818 個路徑。本機原始碼庫當次 HEAD 為 `00f3b99d575e6a40eec1550ce149e16222773f47`，共 8,701 個路徑，和 v0.2.28 有 354 個路徑不同。這三份資料不能代替[12 月 18 日的本機服務紀錄](qwen4-workstation.md)，該次 Terminal 是 v0.2.28，引擎回報 0.1.79。
- LayerFerry 以 `1ac82a0` 的六章設計為差距評估起點。這次讀取上游完整 Git 樹，逐檔核對物件 ID 與大小，對程式類檔案掃描引入和宣告，依模組追查實作、測試與套件決策。表內是人工挑選的定位點。覆蓋率以路徑歸類計算，不能推論每行都經人工審查、每個分支都執行過，或發行套件包含所有原始碼。
- 範圍限於該提交追蹤的內容，包含內附第三方、腳本、測試與非程式資產。沒有下載模型、執行上游腳本、編譯 Strata 或產生新推論跑分。外部依賴、發行二進位及本機未提交檔案不屬於上游樹。

| 上游目錄 | 全部檔案 | 程式、建置及腳本類 | 這類檔案行數 | 較 v0.2.28 新增 | 同路徑變動 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `engine` | 3,232 | 3,077 | 1,389,695 | 448 | 381 |
| `terminal` | 1,915 | 1,634 | 406,311 | 181 | 195 |
| `app` | 1,468 | 1,131 | 152,251 | 69 | 199 |
| `tools` | 298 | 208 | 41,836 | 33 | 37 |
| `.github` | 35 | 32 | 2,983 | 2 | 3 |
| `docs` | 2,903 | 316 | 36,463 | 315 | 32 |
| `notices` | 3 | 0 | 0 | 0 | 0 |
| 根目錄檔案 | 9 | 3 | 164 | 0 | 2 |
| 合計 | 9,863 | 6,401 | 2,029,703 | 1,048 | 849 |

檔案內容合計 188,829,658 bytes，逐路徑計算。同名路徑按 Git mode 和 blob ID 比較，未推斷改名。7,966 個相同、1,048 個新增、849 個變動，另有舊版獨有的 `terminal/serve/test_qwen4_serve_e2e.py`、`terminal/tools/q4s_mock_engine.py`、`terminal/tools/qwen4_argv_probe.py`。三個舊路徑不計入新版各組。程式類含測試、內附相依、範本與建置描述，行數含空白及註解，不能直接當成引擎的有效程式行數。

## 64 組對照

ST 是本次按責任切分的索引。跨模組依賴仍需一起看，例如 ST43 選程式、ST60 決定打包內容、ST09 才執行主程式。檔案數含同目錄內的測試與資產。最後一欄連到 LayerFerry 各章驗收表，編號代表待驗證條件。

- **補強 40 組**。原提案缺少關鍵規則、成本或失敗判準，已補入相應章節。多組可以共同指向同一個缺口。
- **既有 6 組**。原設計已有對應處理，保留原先驗收。
- **延後 11 組**。首輪限制能力或拒絕相關組合，保留將來加入時要驗證的前提。
- **界外 7 組**。記錄和推論的邊界，驗收編號只檢查相鄰介面。例如插件列的檢查是拒絕未支援的輸入。

### 建置、移植、檔案、啟動與多卡

| 編號與範圍 | 檔案數 | 原始碼依據 | 處理 | LayerFerry 的取捨與檢查 | 驗收 |
| --- | ---: | --- | --- | --- | --- |
| ST01 引擎建置與目標 | 21 | [建置目標](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/CMakeLists.txt#L54-L65) | 補強 | 建置會限制 CPU 指令集與編譯目標。將編譯、驅動、載入和實跑四種結果分開，另驗 SM 7.5。 | [R1](design/07-runtime.md#6-驗收案例) |
| ST02 第三方程式與授權 | 227 | [來源聲明](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/LICENSE#L1-L12) | 界外 | 原始碼與內含套件各有來源及聲明。本次只記設計依據。若日後連結或散布外部元件，另列版本與各自的聲明。 | [R1](design/07-runtime.md#6-驗收案例) |
| ST03 引擎測試與微基準 | 503 | [階段預留反例](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/tests/program/stage_reserve_test.cpp#L1-L10) | 補強 | 將離線預留與實際高水位分開，加入末卡捕捉後超支、少 1 byte 和讀取途中失效三種反例。 | [R5](design/07-runtime.md#6-驗收案例)、[B3](design/03-placement.md#6-規劃器驗收)、[W6](design/06-model-placement.md#驗收案例) |
| ST04 Metal 移植 | 235 | [Metal 視窗](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/metal/src/engine/window.cpp#L1-L10) | 延後 | 驗證視窗可換裝置實作，主機仍掌管協定與列讀取。若支援統一記憶體，要另建共用池，不能把 RAM 與 VRAM 相加。 | [R1](design/07-runtime.md#6-驗收案例)、[B4](design/03-placement.md#6-規劃器驗收) |
| ST05 SYCL 移植 | 356 | [SYCL 建置](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/sycl/CMakeLists.txt#L1-L10) | 延後 | 有獨立移植檔與共用來源，需按實際編入的版本驗數值。首輪不宣告 Intel 後端。 | [R1](design/07-runtime.md#6-驗收案例)、[V3](design/08-verification.md#4-驗收案例) |
| ST06 模型檔案與張量目錄 | 12 | [區間驗算](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/artifact/gguf_reader.cpp#L29-L54) | 既有 | 張量終點需落在下一張量或檔尾之前，填充不算有效資料。維持離線清單、截斷與重疊反例。 | [L1](design/02-gguf.md#6-驗收)、[L3](design/02-gguf.md#6-驗收)、[B1](design/03-placement.md#6-規劃器驗收) |
| ST07 量化、反量化與 ISA | 48 | [量化派送](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/quant/dispatch.cpp#L15-L36) | 補強 | 區分量化種類、運算規則和 CPU 指令集。格式能解碼但無批次核心時不得直接判可推論。 | [R1](design/07-runtime.md#6-驗收案例)、[V3](design/08-verification.md#4-驗收案例) |
| ST08 平台記憶體與 I/O | 24 | [Windows 直接讀](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/platform/direct_file.cpp#L182-L217) | 既有 | 無緩衝讀取需要實際裝置對齊與完成通知。只有 API 受理還不能回收緩衝。 | [W3](design/06-model-placement.md#驗收案例)、[W6](design/06-model-placement.md#驗收案例) |
| ST09 引擎入口與執行選項 | 4 | [主程式 PLE 決策](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/program/generate.cpp#L7363-L7375) | 補強 | 顯式設定會影響自動常駐判斷。凍結每項來源，比較 requested、resolved 與實際配置。 | [R2](design/07-runtime.md#6-驗收案例)、[W5](design/06-model-placement.md#驗收案例)、[M2](design/01-modules.md#6-契約驗收) |
| ST10 分層啟動與資源保留 | 6 | [切點打分](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/program/split_rules.hpp#L110-L144) | 補強 | 各段需保有能跑提示的最低額度，重新比較預估延遲與最小餘量，測不對稱卡序。 | [B5](design/03-placement.md#6-規劃器驗收)、[R4](design/07-runtime.md#6-驗收案例)、[M3](design/01-modules.md#6-契約驗收) |
| ST11 請求槽、合批與中斷 | 21 | [提示讓出](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/program/prefill_yield.hpp#L1-L15) | 延後 | 長提示可按小段讓出執行權。P5 僅在已提交邊界輪替，先在單槽驗證取消及背壓。 | [M5](design/01-modules.md#6-契約驗收)、[R6](design/07-runtime.md#6-驗收案例)、[R8](design/07-runtime.md#6-驗收案例) |
| ST12 裝置拓撲與傳輸 | 19 | [傳輸選路](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/mgpu/transport_choice.cpp#L20-L55) | 補強 | 逐方向驗可達、資料與時間。鏈路對應卡序和資料量級，不能只查 peer access。 | [R3](design/07-runtime.md#6-驗收案例) |
| ST13 層內切分引擎 | 139 | [同層切頭](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/split/src/card_split.hpp#L8-L28) | 延後 | 層內切分還有頭數整除、複製與合併成本，和整層分段不同。首版不列入自動搜尋。 | [B5](design/03-placement.md#6-規劃器驗收)、[R1](design/07-runtime.md#6-驗收案例) |
| ST14 專家平行與集合通訊 | 11 | [專家平行](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/comm/uniep.hpp#L1-L17) | 延後 | 同一列對每個目的地只複製一次。若加入跨程序集合通訊，另驗成員、逾時與全組中止。 | [D3](design/04-experts.md#6-調度驗收)、[R7](design/07-runtime.md#6-驗收案例) |

### 核心資料結構、狀態、算子與 Qwen4

| 編號與範圍 | 檔案數 | 原始碼依據 | 處理 | LayerFerry 的取捨與檢查 | 驗收 |
| --- | ---: | --- | --- | --- | --- |
| ST15 模型幾何與載入布局 | 20 | [逐族布局](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/family_layout.hpp#L1-L15) | 補強 | 從模型族判斷必要張量及預設值。列目錄、算容量和可執行要分級。 | [L4](design/02-gguf.md#6-驗收)、[W1](design/06-model-placement.md#驗收案例)、[W2](design/06-model-placement.md#驗收案例) |
| ST16 專家來源、快取及交換 | 24 | [專家補集](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/core/expert_source.cpp#L228-L272) | 補強 | 核對主卡、輔助卡、主機專家的覆蓋與重疊。反查非連續 ID，分開統計預測、實際命中與派送前已就緒的數量。 | [D1](design/04-experts.md#6-調度驗收)、[D4](design/04-experts.md#6-調度驗收)、[D6](design/04-experts.md#6-調度驗收)、[V5](design/08-verification.md#4-驗收案例) |
| ST17 遠端專家與 PCIe 分工 | 9 | [輔助卡驗證](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/core/peer_experts.cpp#L55-L71) | 補強 | 能開啟 peer 未必能正確複製。先驗兩方向的內容，另驗非等權合併，再量 B 的交接與等待。 | [D2](design/04-experts.md#6-調度驗收)、[D3](design/04-experts.md#6-調度驗收)、[R3](design/07-runtime.md#6-驗收案例) |
| ST18 固定頁與傳輸緩衝 | 15 | [固定頁預留](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/pin_budget.hpp#L1-L23) | 補強 | 專家池不能占光傳輸與狀態必需頁面。保留必要工作及排空額度，再允許預取。 | [B4](design/03-placement.md#6-規劃器驗收)、[R4](design/07-runtime.md#6-驗收案例) |
| ST19 KV、虛擬位址與彈性容量 | 17 | [共享頁準備](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/shared_kv_plan.hpp#L123-L153) | 補強 | 先驗全部頁面數量再改引用。把虛擬預約、實體映射、尾頁複製與可恢復長度分開。 | [C1](design/05-context.md#7-驗收與停止條件)、[C3](design/05-context.md#7-驗收與停止條件)、[C5](design/05-context.md#7-驗收與停止條件)、[R5](design/07-runtime.md#6-驗收案例) |
| ST20 對話檢查點與外存 | 31 | [快照位置](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/prompt_checkpoint_grid.hpp#L2-L14) | 補強 | 分段須在一致的提交位置保存。單槽先驗雙版本峰值，對話外存另有隔離與配額。 | [C4](design/05-context.md#7-驗收與停止條件)、[C5](design/05-context.md#7-驗收與停止條件) |
| ST21 草稿、驗證與詞表 | 49 | [草稿成本](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/spec/controller.cpp#L8-L34) | 延後 | 提議、驗證和拒絕回復都要計費。跨詞表或未確認狀態格式時禁用，不能只看接受率。 | [C7](design/05-context.md#7-驗收與停止條件)、[V8](design/08-verification.md#4-驗收案例) |
| ST22 逐層執行、圖與錯誤 | 21 | [圖輸入](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/core/session.cpp#L458-L472) | 補強 | 圖保存位址。每步重填位置、頁表和查表輸入，另保留首個裝置錯誤。 | [M4](design/01-modules.md#6-契約驗收)、[R5](design/07-runtime.md#6-驗收案例)、[R7](design/07-runtime.md#6-驗收案例) |
| ST23 架構開關及其他核心策略 | 90 | [Turing 選路](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/sm75_series.hpp#L1-L15) | 補強 | 特定型號開關要逐建置驗證。共用目錄也含 NVMe 專家排程，須沿 ST35、36 核對模型實際呼叫點。 | [R1](design/07-runtime.md#6-驗收案例)、[V3](design/08-verification.md#4-驗收案例)、[W6](design/06-model-placement.md#驗收案例) |
| ST24 外部列讀取與 n-gram | 15 | [讀取工作者](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/ngram/ple_reader.cpp#L349-L380) | 補強 | 核對槽位是單頁或雙頁，分開預取、保活與必要讀取。驗證外部列向量確實取代原表 gather。 | [C2](design/05-context.md#7-驗收與停止條件)、[W3](design/06-model-placement.md#驗收案例)、[W4](design/06-model-placement.md#驗收案例)、[W5](design/06-model-placement.md#驗收案例)、[W6](design/06-model-placement.md#驗收案例) |
| ST25 CPU 專家算子與工作池 | 83 | [Windows 工作池](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/cpu/pool_affinity_win.hpp#L15-L36) | 補強 | 分開管理自有工作者與呼叫端的親和性。記錄處理器群組、實體封裝與記憶體實際落點。 | [D6](design/04-experts.md#6-調度驗收)、[R3](design/07-runtime.md#6-驗收案例) |
| ST26 QSA、KV 與位置運算 | 62 | [串流 KV](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/cuda/kv_stream.cu#L802-L818) | 補強 | 整層暫存與主機完整鏡像要另計。增加相同常駐量、不同前綴搬運量的對照。 | [C3](design/05-context.md#7-驗收與停止條件)、[V6](design/08-verification.md#4-驗收案例) |
| ST27 GDN、殘差與正規化 | 28 | [GDN 反例](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/gdn_parity.cpp#L1-L16) | 補強 | 相同形狀仍可能配錯頭、顛倒衰減或卷積方向。讓小模型分別偵測。 | [C1](design/05-context.md#7-驗收與停止條件)、[C2](design/05-context.md#7-驗收與停止條件)、[V1](design/08-verification.md#4-驗收案例)、[V2](design/08-verification.md#4-驗收案例) |
| ST28 路由與專家算子 | 26 | [固定形狀路由](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/cuda/native_router.cu#L45-L56) | 補強 | 此核心含 512／10 的特定幾何，不能直接套用本機 256／8。加入形狀不符合的拒絕測試。 | [L4](design/02-gguf.md#6-驗收)、[D4](design/04-experts.md#6-調度驗收)、[R1](design/07-runtime.md#6-驗收案例) |
| ST29 取樣與驗證算子 | 16 | [貪婪取樣](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/cuda/sampler.cu#L103-L128) | 既有 | 保留末列 argmax、同分、合法遮罩及停止 ID 的驗收。隨機取樣另測分布與可重現條件。 | [M6](design/01-modules.md#6-契約驗收)、[C7](design/05-context.md#7-驗收與停止條件) |
| ST30 通用算子、後端適配與對照 | 125 | [反量化](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/cuda/dequant_bf16.cu#L1-L13) | 補強 | 精度轉換、重排和平台適配須逐型別比原始解碼。禁止把同名核心當成數值相同。 | [B3](design/03-placement.md#6-規劃器驗收)、[V3](design/08-verification.md#4-驗收案例) |
| ST31 提示分塊、工作區及複製 | 100 | [提示暫存借用](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/prefill/loan_rules.hpp#L1-L14) | 補強 | 區分真實列數和對齊後容量。借槽可能改變專家分工。路由發布前已送出的複製仍須計費。 | [B3](design/03-placement.md#6-規劃器驗收)、[R5](design/07-runtime.md#6-驗收案例)、[D5](design/04-experts.md#6-調度驗收)、[V6](design/08-verification.md#4-驗收案例) |
| ST32 Qwen4 獨立實作與實驗 | 169 | [獨立分級](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/q4lite/q4_tier.hpp#L1-L12) | 補強 | 獨立引擎可透過映射直接讀主機權重。先辨識實際執行入口，再區分 CPU 算與 GPU 遠端讀。 | [R2](design/07-runtime.md#6-驗收案例)、[D6](design/04-experts.md#6-調度驗收) |
| ST33 Qwen4 快取橋接 | 4 | [狀態轉換](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/bridge/q4_cache_bridge.hpp#L1-L22) | 延後 | 跨模型狀態轉換屬獨立研究。正式前綴只接受完整相容身分，否則重放 token。 | [C5](design/05-context.md#7-驗收與停止條件)、[V4](design/08-verification.md#4-驗收案例) |

### 其他模型架構

| 編號與範圍 | 檔案數 | 原始碼依據 | 處理 | LayerFerry 的取捨與檢查 | 驗收 |
| --- | ---: | --- | --- | --- | --- |
| ST34 qwen35moe 家族入口 | 11 | [qwen35moe 入口](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/qwen35/q36_main.cpp#L1-L5) | 延後 | 以實際架構與支援的算子選轉接器。名稱相近不代表能共用 Qwen4 的層型或查表參數。 | [L4](design/02-gguf.md#6-驗收)、[W2](design/06-model-placement.md#驗收案例) |
| ST35 HY4 雙載入路徑 | 213 | [HY4 混合層](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/hy4flash_gguf/engine.cpp#L102-L131) | 補強 | 前導一般 FFN 不占專家序號。分開實體層與 MoE 序號。另查冷專家如何把預取提升為必要讀取。 | [W2](design/06-model-placement.md#驗收案例)、[D1](design/04-experts.md#6-調度驗收)、[W6](design/06-model-placement.md#驗收案例) |
| ST36 Inkling2 系列 | 157 | [循環使用實體層](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/inkling2/cuda/ink_runner.cuh#L6464-L6494) | 補強 | 按實體層計權重，按造訪次序記執行與狀態。多列共用冷專家時，先去重再按容量分批。 | [W2](design/06-model-placement.md#驗收案例)、[D5](design/04-experts.md#6-調度驗收)、[W6](design/06-model-placement.md#驗收案例)、[V5](design/08-verification.md#4-驗收案例) |
| ST37 Ling 系列 | 137 | [分段專家儲存](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/ling32/ling32_tier_store.cu#L270-L307) | 延後 | 回收後的槽位與可用槽要區分。不同大小的專家不可沿用 Q8 等長公式。 | [D1](design/04-experts.md#6-調度驗收)、[R5](design/07-runtime.md#6-驗收案例) |
| ST38 NemoChonk 系列 | 145 | [NemoChonk 路徑](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/nemochonk/ncx/ncx_main.cu#L1-L12) | 補強 | 此路徑將主幹解碼、專家保留編碼。落盤格式和實際配置逐群組記錄，不宣告此模型可載入。 | [B3](design/03-placement.md#6-規劃器驗收)、[W2](design/06-model-placement.md#驗收案例) |
| ST39 影像生成引擎 | 43 | [影像生成](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/image/dit/qi21_dit.cu#L1-L15) | 界外 | 擴散影像生成與文字模型讀圖有不同的計算圖和工作區。首版不註冊影像任務。 | [R8](design/07-runtime.md#6-驗收案例) |

### 終端、控制層、服務與模型工具

| 編號與範圍 | 檔案數 | 原始碼依據 | 處理 | LayerFerry 的取捨與檢查 | 驗收 |
| --- | ---: | --- | --- | --- | --- |
| ST40 終端測試與相容性套件 | 1,144 | [提示中斷測試](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/test_cancel_in_prefill_10201.py#L1-L15) | 補強 | 模擬客戶端在長提示途中離線。下一請求不能被舊 ticket 永久占住，也不接收舊輸出。 | [M5](design/01-modules.md#6-契約驗收)、[R6](design/07-runtime.md#6-驗收案例)、[R8](design/07-runtime.md#6-驗收案例) |
| ST41 啟動器、包裝命令與終端 | 53 | [啟動結果](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_cli/launch/runner.py#L174-L184) | 補強 | 區分模型已準備、程序已啟動、服務就緒及重用既有實例。離線檢查不建立服務。 | [M1](design/01-modules.md#6-契約驗收)、[R7](design/07-runtime.md#6-驗收案例) |
| ST42 本機發現與 GGUF 預檢 | 14 | [預檢器](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/gguf_preflight.py#L1-L10) | 既有 | 可解析目錄不等於內容驗證。保留檔案租約、範圍、分片角色及摘要，測同名等長的兩版 Q8。 | [L1](design/02-gguf.md#6-驗收)、[L2](design/02-gguf.md#6-驗收)、[L5](design/02-gguf.md#6-驗收) |
| ST43 Qwen4 型別、容量與選路 | 6 | [Qwen4 程式選擇](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/qwen4_family.py#L242-L267) | 補強 | 入口、套件與形狀要分開。依格式核對上下文上限，明列要求、實際長度與品質門檻。 | [R2](design/07-runtime.md#6-驗收案例)、[C6](design/05-context.md#7-驗收與停止條件)、[V7](design/08-verification.md#4-驗收案例)、[V8](design/08-verification.md#4-驗收案例) |
| ST44 卡序、硬體與記憶體政策 | 17 | [主卡與卡序](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/gpu_roles.py#L1-L12) | 補強 | 此處 Main 在末段。用 UUID 映射第一段與輸出段，逐卡驗算不同切點和外移 KV。 | [B2](design/03-placement.md#6-規劃器驗收)、[B5](design/03-placement.md#6-規劃器驗收)、[R3](design/07-runtime.md#6-驗收案例) |
| ST45 校準、參數調校與效能紀錄 | 15 | [調校工作階段](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/tune_session.py#L1-L11) | 補強 | 調校用獨立的設定副本，實測、推薦與套用分開。失敗樣本不得補造分數。 | [V5](design/08-verification.md#4-驗收案例)、[V6](design/08-verification.md#4-驗收案例) |
| ST46 元件、模型取得與更新 | 18 | [元件更新](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/engine_update.py#L1-L14) | 界外 | 下載及更新不是首版推論流程。外部元件異動後清除相關能力與校準的有效性。 | [R1](design/07-runtime.md#6-驗收案例) |
| ST47 設定、程序管理及其他模型 | 58 | [設定世代](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/state_epoch.py#L1-L15) | 補強 | 舊預設與手動設定保留不同來源。只輸出升級差異，不覆寫使用者設定。 | [R1](design/07-runtime.md#6-驗收案例) |
| ST48 啟動、程序存活與恢復 | 17 | [卡死與期限](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/server.py#L477-L490) | 補強 | 區分冷啟動、I/O 緩慢、停止進度、取消與排空。致命錯誤後不得繼續用舊實例。 | [B6](design/03-placement.md#6-規劃器驗收)、[R6](design/07-runtime.md#6-驗收案例)、[R7](design/07-runtime.md#6-驗收案例) |
| ST49 對話輸入、模板與輸出 | 16 | [Qwen4 對話參數](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/qwen4_dialect.py#L26-L66) | 補強 | 本地模板值及外部 API 別名要先解析成有效參數。驗證實際渲染、ID、停止字串。 | [L6](design/02-gguf.md#6-驗收)、[V4](design/08-verification.md#4-驗收案例) |
| ST50 服務介面、工具與結構化輸出 | 12 | [結構化輸出](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/structured.py#L1-L10) | 延後 | 模型生成與協定驗證分離。若未支援工具或輸出格式，先拒絕，不得當一般文字繼續。 | [R8](design/07-runtime.md#6-驗收案例) |
| ST51 監測、操作頁與其餘服務 | 71 | [效能匯出](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/prometheus.py#L1-L12) | 補強 | 指標格式可另接，先分清計時邊界、樣本量、後端來源和缺值。 | [R2](design/07-runtime.md#6-驗收案例)、[V6](design/08-verification.md#4-驗收案例)、[V8](design/08-verification.md#4-驗收案例) |
| ST52 轉檔、模型準備與視覺 | 245 | [分片轉換](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/qwen4_split_gguf.py#L50-L82) | 既有 | 比對合併矩陣切片、主網路及草稿的實際區間。衍生物只按來源及轉換版本重用。 | [W1](design/06-model-placement.md#驗收案例)、[L1](design/02-gguf.md#6-驗收)、[L5](design/02-gguf.md#6-驗收) |
| ST53 離線參考、效能分析與工具 | 223 | [熱度檔](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/make_profile.py#L1-L12) | 補強 | 排名缺鍵會限縮能放的專家。要求鍵全集、穩定補齊與校準身分，熱度不等於實際命中。 | [D6](design/04-experts.md#6-調度驗收)、[V5](design/08-verification.md#4-驗收案例) |
| ST54 安裝與依賴 | 6 | [安裝流程](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/setup.py#L1-L11) | 界外 | 安裝、下載和一鍵啟動不進首版。CLI 只接受指定的本機權重及執行元件。 | [R1](design/07-runtime.md#6-驗收案例) |

### 應用、發布、基準、CI 與文件

| 編號與範圍 | 檔案數 | 原始碼依據 | 處理 | LayerFerry 的取捨與檢查 | 驗收 |
| --- | ---: | --- | --- | --- | --- |
| ST55 桌面包裝與程序監督 | 117 | [桌面程序監督](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/app/desktop/src-tauri/src/supervisor.rs#L1-L18) | 延後 | 只取程序所有權與關閉語意。關閉客戶端不等於模型已釋放，必須看實例退出及資源基線。 | [R7](design/07-runtime.md#6-驗收案例) |
| ST56 宿主、控制層與工作佇列 | 126 | [宿主排隊](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/app/host/server/request-queue.mjs#L1-L25) | 補強 | 等待中的請求可取消。單槽服務區分忙碌、排空、額滿與故障。 | [R6](design/07-runtime.md#6-驗收案例)、[R8](design/07-runtime.md#6-驗收案例) |
| ST57 代理與插件 | 47 | [代理橋接](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/app/host/server/agent/agent-bridge.mjs#L1-L16) | 界外 | 代理工作、工具程序及插件不放入推論核心。首版輸入契約拒絕工具執行請求。 | [R8](design/07-runtime.md#6-驗收案例) |
| ST58 介面、狀態與本地化 | 561 | [對話保存](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/app/host/src/lib/session-persist.ts#L1-L16) | 界外 | 使用者對話檔與引擎狀態快照分開。清除運算快取不得改動使用者對話。 | [C5](design/05-context.md#7-驗收與停止條件)、[R8](design/07-runtime.md#6-驗收案例) |
| ST59 應用測試、腳本與建置 | 617 | [跨元件測試](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/app/host/tests/qwen4-on-main.test.mjs#L1-L20) | 補強 | 啟動器、套件和選路規則應共用同一組輸入向量，避免舊開關選到已移除的入口。 | [R1](design/07-runtime.md#6-驗收案例)、[R2](design/07-runtime.md#6-驗收案例) |
| ST60 發布、打包與部署 | 157 | [套件開關](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/tools/packaging/package_engine.py#L170-L189) | 補強 | 原始碼有功能不等於發行包包含它。清單與實際符號、啟動探測、輸出事件逐項核對。 | [R1](design/07-runtime.md#6-驗收案例)、[R2](design/07-runtime.md#6-驗收案例) |
| ST61 基準、格式研究與量化工具 | 114 | [跨引擎基準](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/tools/bench/bench_vs_llama.py#L1-L15) | 補強 | 外部基準的伺服器 prompt 時間與使用者首字時間分開。量化製作另案。 | [V4](design/08-verification.md#4-驗收案例)、[V8](design/08-verification.md#4-驗收案例) |
| ST62 CI 與相依檢查 | 65 | [指令集檢查](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/tools/check_isa_guard.py#L1-L18) | 補強 | 能力探測本身也要能在最低支援 CPU 上執行。校驗依賴來源，分層安排離線與實機驗收。 | [R1](design/07-runtime.md#6-驗收案例)、[V3](design/08-verification.md#4-驗收案例) |
| ST63 文件、歷史與樣本 | 2,903 | [Qwen4 文件](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/QWEN4_35B.md#L9-L21) | 既有 | 文件提供待查證的入口。歷史腳本和舊跑分僅列背景，不當成本機執行證據。 | [V8](design/08-verification.md#4-驗收案例) |
| ST64 版本庫中繼資料 | 5 | [版本庫入口](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/README.md#L14-L21) | 界外 | 追蹤上游版本與資料位置。徽章、貢獻及專案中繼資料不增加推論功能。 | [V8](design/08-verification.md#4-驗收案例) |

## 如何重新核對完整路徑

[CSV](strata-modules.csv)每列列出責任範圍、正規表示式、檔案及行數、新增和變動數、處理方式、驗收編號、代表檔案與行號，以及該組的路徑清單摘要。以 Git 的 UTF-8 相對路徑、正斜線和原始大小寫，依 CSV 順序從字串開頭比對，第一個符合的群組取得該路徑。詳細規則排在涵蓋整個目錄的規則前。沒有符合的路徑就停止，另行審視。每個群組內將路徑排序，每個路徑後接 LF 再串接。摘要只檢查分組，內容身分由前述 Git 提交和 tree 決定。

下例以 Python 3 在 LayerFerry 根目錄執行，將 `repo` 換成已取得該提交的 Strata Git 目錄。只讀取路徑，不需要切換分支。可從 `groups` 逐一查到每組的檔案清單。

```python
import csv
import hashlib
import re
import subprocess

repo = "/path/to/Strata"
rev = "1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2"
with open("docs/strata-modules.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
groups = {row["module_id"]: [] for row in rows}
assert len(groups) == len(rows) == 64
rules = [(row["module_id"], re.compile(row["path_regex"])) for row in rows]
raw = subprocess.check_output(
    ["git", "-C", repo, "ls-tree", "-r", "-z", "--name-only", rev]
)
paths = raw.decode("utf-8").split("\0")
assert paths.pop() == ""
assert len(paths) == len(set(paths)) == 9863
for path in sorted(paths):
    owner = next((key for key, pattern in rules if pattern.match(path)), None)
    assert owner is not None, path
    groups[owner].append(path)
for row in rows:
    members = groups[row["module_id"]]
    assert len(members) == int(row["files"])
    assert row["example_path"] in members
    data = "".join(path + "\n" for path in members).encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == row["paths_sha256"]
print(len(groups), len(paths))
```

程式類判定採檔名 `CMakeLists.txt`、開頭為 `#!` 或以下任一副檔名，副檔名轉小寫後判斷。行數為 LF 數量再加非空且未以 LF 結尾的末行。其餘只做檔案與變動統計。

```text
.py .cpp .c .h .hpp .cuh .cu .inl .inc .metal .mjs .ts .tsx .sh .cmake
.js .rs .tpp .mm .ps1 .bat .css .html .jinja .cjs .patch .nsi .yml .yaml .toml .tmpl
```

下次換版時，先列出新增、改動與消失的路徑，再檢查命中通用規則的新增檔是否需要獨立分組。逐項更新代表行號、能力假設與受影響的驗收。若僅更新上游文件，仍保留本機舊執行紀錄的版本，不能改寫成新版實測。
