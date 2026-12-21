# LayerFerry 設計紀錄

- 2026-12-21 專案選定 Windows x64、Rust + CUDA、Qwen4 MoE 單一引擎，仍在設計階段。Rust 持有計畫與唯一提交權，CUDA 工作由所屬裝置執行緒排空。Strata、llama.cpp 只作外部研究。見[開工計畫](docs/start-plan.md)。
- 2026-12-21 [模型庫設計](docs/architecture.md#專案目錄與模型管理)選定根 `models/`，可明選外部磁碟。entry 定位副本，profile 限定規格，完整內容決定模型身分。每個實例只載入一組來源。搬家或換版須重查租約、路徑能力與預算。目錄和命令尚未建立。
- [T00 的三種證據](docs/design/08-verification.md#k05-驗檔和搬移的分別放行)分開判定。空庫只能驗控制流程，一份真實三檔可驗兩次，實體搬移另取證據。先排空來源才發布整批。模型識別與磁碟條件不同，換磁碟依 [K17](docs/design/07-runtime.md#k17-換位置後的續跑判定) 重驗相依結果。

- T00 只驗 Tiny 三檔，T01 是隔離的 Python 參考，T02 驗 Rust CPU。T03 才編入 CUDA。兩種建置的模型身分可相同，建置和套件身分不同，依 [Z11](docs/design/07-runtime.md#z11-整批證據與續跑)禁止跨建置引用成功批次。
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
