# LayerFerry 開發紀錄

- 2026-12-22 v0.1.12 [QSA 同分選列](docs/tiny-cpu.md#v0112-qsa-同分選列)：`%LOCALAPPDATA%/LayerFerry/v0112-native-01/verified/summary.json`（SHA-256 `4fe8f0064c95f067b060f24cd04935a17d89d1e2ef5f747935833df92e36c0c8`）。正負零反例已修正。上游只更換同分組後 136 筆與穩定組一致，快取 12 次通過；七例未修改原生差異保留，非原生全過。Rust 89、Python 79。下一步 HC 逐站驗證。

- 2026-12-22 v0.1.11 [Y07 Embedding 與 RMSNorm](docs/tiny-cpu.md#v0111-y07-embedding-與-rmsnorm)：`%LOCALAPPDATA%/LayerFerry/v0111-norm-01/verified/summary.json`（SHA-256 `cb69ba4408dd0ae16cf3245216e101fd6601cc50b937a0ca5dc1a53b2a362b59`），核對 23 份報告與清單、126 個來源。`norm-reference/` 的獨立輸入與 `verified/norm/` 的測試圖候選分開留存，另起目錄重跑四檔逐位元相同。原始及合成嵌入核對 0、42、248319，圖與正式 CLI 都拒絕 248320。34 站單站與串接各 450/450，另有 170 組合成輸入、35 個故障對照。壞嵌入布局、正規化溢位不提交；重送狀態與冷重算一致。Rust 88、Python 74。原生 FP32 48/50、Y11 256/261，兩組穩定選擇各 50/50、261/261；和 v0.1.10 相比沒有新增差異。Y03 長原生仍不具參考資格。下一步把 HC 四路混合、注入與末端輸出從既有觀察重算擴充為獨立凍結輸入的逐站驗證，T02 未結案。

- 2026-12-22 v0.1.10 [Y07 GDN](docs/tiny-cpu.md#v0110-y07-gdn)：`%LOCALAPPDATA%/LayerFerry/v0110-gdn-01/verified/summary.json`（SHA-256 `62300bc8a5e7f284a8ec6a23e7bca5b11c057ad505c063d737d60066416de6de`）核對 18 份報告及清單、120 個來源。`gdn-reference/` 是獨立參考；`verified/gdn/` 是 Rust 測試候選；兩組 FP32 整圖共用 `verified/layerferry.exe`。六層 GDN 單站、整段、分段各 468/468，22 欄的整段和分段結果逐位元相同。新增歷史長度、非有限值、衰減與平方和溢位保護，3+1 注錯回滾、取消和重試通過。Rust 84、Python 62。原生 FP32 48/50、Y11 256/261，失敗案例與 v0.1.9 相同；穩定組分別 50/50、261/261。Y03 長原生資格仍未通過。下一步補 Y07 嵌入與 RMSNorm 的獨立對照、錯列及漏 epsilon 首差；T02 尚未結案。

- 2026-12-22 v0.1.9 [Y07 RoPE 與 QSA](docs/tiny-cpu.md#v019-y07-rope-與-qsa)：`%LOCALAPPDATA%/LayerFerry/v019-y07-01/verified/summary.json`（SHA-256 `f576350bc9718df7ced45a22bb8d769f5413238c1db46f855f6a2075a7cfb62f`）列出最終證據，使用 `reference-v2/`、`verified/qsa/`、`verified/layerferry.exe`；`release/`、`reference/`、`verified/trial/` 是中間版本。選擇器按 M 限制可見組，QSA 消耗尾鍵前先驗位置，拒絕非有限索引和新壓縮鍵；6+3 注錯、取消與重試通過。兩種輸入與兩層單站、串接各 92/92；8,212 列遮罩一致。Rust 79、Python 51。正式 FP32 穩定 50/50、原生 48/50，測試混合穩定 261/261、原生 256/261。未放寬容差；長原生 Y03 資格未通過。下一步補 Y07 GDN 逐站、3+1 與故障首差，仍在 T02 CPU。
- 2026-12-21 v0.1.8 [Y03 分段與冷重算](docs/tiny-cpu.md#v018-y03-分段與冷重算)：以 `%LOCALAPPDATA%/LayerFerry/v018-y03-01/verified/summary.json`、`verified/layerferry.exe`、`qual-*` 為準，`release/` 是修正 Z06 長探針前的中間版。先核 v0.1.7 `b2-*` 封存與獨立 A/B，再驗 Rust。正式 `commit_span` 檢查 1–512 列、絕對游標與快取結構。短例原生／穩定各 156/156；長例穩定 139 個共同前綴 × 兩種切法，278 次通過。原生 A/B 自驗於 M=2,052 第 7 層失敗，固定有效分數只改遮罩寬度即可使同分淘汰組改變；該包拒用於 Y03。未改 QSA 同分規則或容差。Rust 69、Python 35 項通過；正式 FP32 與 Y11 兩組逐列結果維持 v0.1.7。下一步按第 08 章補 Y07 的 RoPE 異軸、QSA 因果遮罩與故障首差，仍在 CPU 驗收。

- 2026-12-21 v0.1.7 [Z06 串流核對與留存](docs/tiny-cpu.md#v017-z06-串流核對與留存)：`%LOCALAPPDATA%/LayerFerry/v017-z06-01/` **以 `release/summary.json`、`release/layerferry.exe`、`b2-*` 與 `after-*` 為準**。`final/` 是只驗末列 KV 的中間版，`verified/` 是完整狀態抓出路由錯選、修正前的版本。B 的第五個分塊內，零起算 position 2187、layer 2，第八／九位機率差一個 FP32 間距；改八路 FP32 累加後由 12 號修為 14 號。Rust 63 項、Python 24 項（含 Z06 15 項）通過；兩個短組各 39 個前綴再冷算一遍。長例穩定 139/139，原生於獨立 M=2,052 探針停止。正式 FP32 穩定 50/50、原生 48/50；Y11 穩定 261/261、原生 256/261。原生失敗不得視為通過。T02 下一項優先核對 Y03 原票內抽列／切票／A 冷重算與重送舊 ID 等故障；仍非 CUDA 或正式 GGUF。

- 2026-12-21 v0.1.6 [Z05 CPU 雙端派送](docs/tiny-cpu.md#v016-z05-cpu-雙端派送)：測試限定，兩執行緒模擬，39 列整圖與六組漏槽回滾通過。NumPy 60 批、15,840 槽次，三次報告一致。Rust 57 項通過。`%LOCALAPPDATA%/LayerFerry/v016-z05-01/` 以 **`final/summary.json`**、`final/dispatch.json` 和 `y11-final/report.json` 為準，根層 CLI 和 `y11/` 是加上整圖驗證前的版本。正式 CLI `2fc1c98749a1022e2510247165973dd746aba745486dbdab92c4528cd39cfea3`，無預設功能的派送測試程式 `03cea5cd7b3335203ca13715229c0819dc6bf081fee0bc7f50348fed0c289936`。FP32 本輪重建兩組參考；混合長例核對後沿用 v0.1.5 的獨立參考。原生未通過位置維持 FP32 兩案和混合五點，穩定組皆通過。T02 待辦首先是第 03 章 Z06 證據留存、配額與中斷負例；沒有主張 CUDA 派送或正式放行。

- 2026-12-21 v0.1.5 [Y11 長例與 MoE 修正](docs/tiny-cpu.md#v015-y11-長序列與路由)：`%LOCALAPPDATA%/LayerFerry/v015-y11-long-01/`。只讀 `q8-native`、`q8-stable` 對照兩次候選；`candidate-01` 為修正前（自由生成 M=4,151 專家 5、11 反序），`candidate-02/report.json` 為修正後（穩定 261/261、原生 256/261，測試程式 `e8d758ea50ce9dd4a9f11c5d05e1ecbcbaccbb3ae64d11c0598621fc381ab378`）。`history-prefill` 驗證第 3 層提示選列影響後續第 7 層。FP32 正式 CLI 以 **`final/`** 為準，SHA-256 `7c7f0314b2c466225a2395e4cc1915dfc8a6682560c62f60ab20a8b3918b1946`，穩定 50/50、原生 48/50；根層 CLI 為修正前。Rust 48 項通過，另含混合長例檢查器四個 Python 測試。T02 未結案，下一項可按第 04 章 Z05 驗混合派送分母與缺槽。

- 2026-12-21 v0.1.4 [Y11](docs/tiny-cpu.md#v014-y11-混合精度測試)：Rust CPU 混合 Tiny 限測試端，八層 routed down 以 Q8_0 儲存，按選中專家還原 FP32。`tests/reference/quant.py` 比對 8,192 塊、256 個矩陣向量積、四個末列與八步生成通過。K07/X04 僅合成派送編碼。正式 CLI 仍為 FP32；`%LOCALAPPDATA%/LayerFerry/v014-y11-01` 內 y11.json、native.json（48/50）、stable.json（50/50），CLI SHA-256 `0b8e050135251e2351a5b9b38c7d340b19d546465dda684f880febc96fe67301`。後續補混合長序列和故障矩陣，T02、T09 未結案。

- 2026-12-21 v0.1.3 測試補強：[PLE/HC](docs/tiny-cpu.md#ple-與四路-hc-檢查) 使用專案外 ref312，三組分塊、單路探針、卷積脈衝、八個負例通過。Rust 39 項，`%LOCALAPPDATA%/LayerFerry/v013-ple-hc-01` 保存 ple-hc.json、stable.json、native.json，穩定 50/50、原生 48/50（2,052、2,053），CLI `b79b79a3a3d3b169b356427a2904d9171c7a65b2520e9ce388e451958bfe928b`。新增觀察點限 cfg(test)，不變更正式計算。T02 仍需 Y11 量化與派送驗證及正式報告。

- 2026-12-21 v0.1.3：QSA 依 Z07 保留帶位置的原始尾鍵。Rust 逐列至 2,053，八個取消回滾及續算邊界通過。NumPy 由實際層輸入逐步驗 39 列 GDN 與 QSA、七種負例，見 [狀態測試](docs/tiny-cpu.md#v013-gdn-與-qsa-狀態核對)。本機 `%LOCALAPPDATA%/LayerFerry/v013-full-01` 中 `stable-final.json` 50/50、`native-final.json` 48/50（2,052 與 2,053 選列差異），最終 CLI SHA-256 `7d918f525ccf78818138de4e4308e8996ee6680091cc78270a8a5793b6d1e2a5`。狀態證據來自測試版；不涵蓋快照匯入、主機外移或 GPU。後續補 PLE、HC 獨立核對，T02 尚未完整放行。

- 2026-12-21 v0.1.2 重新建置 CPU release，執行檔 SHA-256 `841426b3cb9d516a7c6d19d8d9cd513066b764a7aadc46b7cb9bded2f866b1ca`。以 `%LOCALAPPDATA%\LayerFerry\ref312\Scripts\python.exe -I` 重建兩組上游參考；本機 torch 2.14.0+cu126 複製到隔離環境，非 Y12 wheel 鎖。報告 `%LOCALAPPDATA%\LayerFerry\v012-full-01`。stable 50/50，native 48/50（2,052、2,053 QSA 選列差異重現），兩組長生成通過。新增 [NumPy MoE 檢查](docs/tiny-cpu.md#moe-單算子重放) 39 前綴 × 8 層通過。下一步處理 GDN、QSA 內部狀態與其他算子。

- 2026-12-21 v0.1.2 加入 `all_rows` 短序列逐前綴和分塊核對，涵蓋現有 RowTrace 與末端全詞表。這是同一 Rust 計算圖的自洽性檢查；下一步以獨立算式核對 Y07 算子，另驗內部快取狀態，不能視為 T02 全部放行。

- 2026-12-21 開發決策：現階段沿用固定隨機權重 Tiny Qwen4 MoE，保留 Qwen4 核心計算路徑，不另訓練對話模型。以逐站數值、路由與序列狀態驗收推論引擎，不以回答語意評分。先驗 CPU，再驗單卡與雙卡；正式 35B 另做實機驗收。

- 2026-12-21 v0.1.1 補 T02 的 [重放與停止測試](docs/tiny-cpu.md#v011-重放與停止測試)。`cfg(test)` 限定，不能當成 K06 正式套件、T09 報告或 GPU 證據。下一步補逐站與全列診斷。

- 2026-12-21 以 Windows x64、Rust + CUDA、Qwen4 MoE 為單一引擎方向。[v0.1.0](docs/tiny-cpu.md) 已跑通固定 Tiny 的 Rust CPU FP32 載入、位置狀態及貪婪 ID 推論。Python 僅做獨立參考。CUDA、GGUF、分詞和磁碟查表仍按[開工計畫](docs/start-plan.md)推進。
- 2026-12-21 [模型庫設計](docs/architecture.md#專案目錄與模型管理)選定根 `models/`，可明選外部磁碟。entry 定位副本，profile 限定規格，完整內容決定模型身分。每個實例只載入一組來源。搬家或換版須重查租約、路徑能力與預算。開發版依執行檔的完整建置後綴找根。可攜版用標記，明確位置優先。庫根不存在和缺少所選模型要分開報錯。
- [T00 的三種證據](docs/design/08-verification.md#k05-驗檔和搬移的分別放行)分開判定。空庫只能驗控制流程，一份真實三檔可驗兩次，實體搬移另取證據。先排空來源才發布整批。模型識別與磁碟條件不同，換磁碟依 [K17](docs/design/07-runtime.md#k17-換位置後的續跑判定) 重驗相依結果。

- T00 只驗 Tiny 三檔，T01 是隔離的 Python 參考，T02 驗 Rust CPU。T03 才編入 CUDA。兩種建置的模型身分可相同，建置和套件身分不同，依 [Z11](docs/design/07-runtime.md#z11-整批證據與續跑)禁止跨建置引用成功批次。
- Tiny 的 [QSA 同分](docs/design/04-experts.md#y02-同分與排名邊界)在固定公式前綴 2,052、2,053 已實際觸發。原生 topk 可選不同區塊。先保留原始結果，再讓上游在選取前啟用穩定排序，兩條參考都重跑。相同下一個 ID 不足以證明注意力相同。
- [計畫 schema 2](docs/design/03-placement.md#k07-混合派送的核心識別)把計算者和布局列入核心鍵，不改來源清單及 T00 的 schema 1。Tiny FP32 與混合 down 共用來源身分，[布局摘要](docs/design/04-experts.md#k08-混合量化的來源與布局)和狀態分開。換版時 CUDA 工作者歸還自有池和 context 後才退出。
- 比較 Strata 時需區分模型格式、啟動器與實際引擎。主程式碼目錄的 BUILD.json 無法單獨識別另行安裝的引擎。
- [Strata 模組對照](docs/strata-audit.md)以固定提交為準。獨立 q4lite 仍有原始碼，v0.2.35 的打包規則已改。分層時 Main 是末段，應以實際卡序與 UUID 核對，不能從編號推斷。
- 雙卡啟動參數只表示使用意圖。用服務狀態核對引擎版本、遙測的啟動紀錄核對切層，再用裝置事件量重疊時間。啟動時的均勻專家排序表也不能當成工作負載的路由熱度。
- Qwen4 的 UD-Q8_K_XL 可共用檔名含 Q6 的 Q8_0 PLE 分片。依明確清單、分片序號、張量角色及完整雜湊核對。區分原始 41 層、40 層主網路與獨立草稿權重，避免重複計算。見[本機調查](docs/qwen4-workstation.md)。
- 2026-12-21 [八組量化目錄](docs/qwen4-quantizations.csv)顯示同為檔案分類 15 的 UD-Q4_K_M 與 XL 使用不同的專家編碼。三類第二片分別是 IQ4_NL、Q5_1、Q8_0，每列 72、96、136 bytes。首軸整除、步幅及 256 KiB 檔尾逐表核對。共用第二片仍須隔離主模型狀態。[九版容量試算](docs/design/03-placement.md#s03-單一模型的規劃與預算)按第二片完整摘要分三組，理論可減少 97,282,180,224 bytes 的重複檔長。來源範圍見 [Q02](docs/design/02-gguf.md#q02-分片與量化區塊)。
- 分層時同時計入 QSA 索引、KV、GDN 循環與卷積、PLE 歷史。按卡檢查容量。Windows 處理器群組與實體封裝可不一致，GPU peer access 必須雙向探測。
- 原始兩片有 912 個張量。第一片主網路 881 個張量拆成 1,021 個邏輯視圖，與本機 trunk 目錄吻合。切片不增加權重 bytes。tokenizer 的 EOS 248046 與 PLE 的歷史分隔 ID 248044 用途不同。見[載入規格](docs/design/02-gguf.md)。

- 2026-12-20 [本機 b11941 探測](docs/design/02-gguf.md#本機-b11941-詞表探測)以明確清單讀到兩片目錄，但詞表不認得 `qwen4`。預先切詞仍無法跳過該載入器。該結果不代表 Rust 的輸入能力。正式 Q8 必須獨立驗詞表、分詞、固定 ID 和 logits。
- 4,096 個輸入生成 128 個 token 時，最後一個輸出可能尚未送回模型。回復時分開追蹤已提交位置與待處理 token。QSA 舊頁外移後仍須可選取，僅還原 KV 不足以重建其他層的狀態。見[狀態契約](docs/design/05-context.md)。
- 同一個 KV 常駐上限可能搭配只存舊頁或主機全量鏡像。整層暫存、圖捕捉、轉換精度和輸出列均會改變峰值，須按[實際布局](docs/design/03-placement.md)重算。末層若裁列，路由指派數也要依實際列數核對。
- [小模型參考值](docs/design/08-verification.md)可抓出頭配對、前文分隔與選區塊等錯誤。通過離線公式不能證明真實 Q8 的精度、CUDA 能力或速度。
- [Tiny Qwen4](docs/design/02-gguf.md#tiny-qwen4-來源與張量驗證) 固定 63b03285，398 個張量。PLE 按 128 個分塊的數字序取 BF16，每列 2 bytes。停止集合為 248044、248046，僅 248044 分隔查表前文。不得套用 Q8_0 的列寬或將隨機權重當作品質基準。
- [Tiny 驗收](docs/architecture.md#tiny-十四項驗收補充)以無快取前綴核對有狀態分塊。KV-A 的 256+1+1 是三張正式票。路由先全體 softmax 再按入選八位總和正規化。原生上游的 CPU 拼表不能證明外部磁碟查表。
- [Tiny 文字映射](docs/design/02-gguf.md#t00-識別碼對照)以 334 筆啟用來源建立描述。28 份一般正規化加一，6 份門控直接用權重。原生 GDN 的 V 頭 h 配對 Q/K 頭 floor(h/2)，轉成交錯布局後才按餘數配對。不可重複轉換 gamma 或衰減參數。
- Qwen4 Q8 的 n-gram 表留在來源檔按列讀取，投影與歷史跟隨消費層。本機第二片資料從 byte 192 開始，Q8_0 每列 136 bytes，可能跨 4 KiB 區塊。每 token 2,176 bytes 是有效資料量，磁碟要求、快取和 GPU 傳輸另計。見[分配與唯讀測例](docs/design/06-model-placement.md)。
- [步驟中止](docs/design/05-context.md#f04-提交後的失敗與交付)只丟棄本步私有結果。單步重試須保留前一步尚未寫出的已提交輸出。交付進度不使運算票過期，快照同時核對[兩個版本](docs/design/05-context.md#n01-運算版本與交付進度)。原生讀取已完成時仍可能有[尚未返回的取消呼叫](docs/design/06-model-placement.md#n04-取消與讀取槽回收)。
- 100% GPU 專家組沒有 CPU 路由。比較[長文 KV 配置](docs/design/03-placement.md#f14-長文同長度對照)時，保持兩路相同的專家清單、精度與輸入。本機 Q8 每卡可用 20 GiB 的假設下，1M 完整 KV 即使只留 75% 專家在 GPU，各卡已知餘額也僅約 84／125 MiB，仍未計齊工作區。

- 第 20 層的[路由反例](docs/design/04-experts.md#n03-跨裝置的精度邊界)顯示合成輸入多一次 FP16 捨入就能改變第八位專家。比較切點要固定轉型位置。相同 INT8 KV 的搬移結果一致，仍須[另驗編碼品質](docs/design/08-verification.md#n07-kv-編碼的品質對照)。
- 本機 Q8 的[草稿層專家](docs/design/02-gguf.md#x10-草稿專家切片與所有權)每個 BF16 投影步幅 2,097,152 bytes。誤套主層 Q8_0 步幅會讓專家 32 落在專家 17 的起點，區間合法仍可能讀錯內容。驗證時同查型別、完整覆蓋與切片內容。
