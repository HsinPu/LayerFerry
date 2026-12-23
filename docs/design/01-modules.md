# 01　專案結構與模組介面

[架構總覽](../architecture.md) · [模型載入](02-gguf.md) · [記憶體配置](03-placement.md) · [專家調度](04-experts.md) · [長上下文](05-context.md)

八章共用一套 Rust + CUDA 推論引擎，首版只處理 Qwen4 MoE。[v0.1.0](../tiny-cpu.md) 已提供 Rust `TinyEngine`、`tiny infer` 與 `test tiny verify`。以下分期介面和完整驗收表包含後續開發項目。第一條完整路徑是 Windows x64、文字、單序列、貪婪解碼。先驗 Tiny，再以原始 GGUF 兩片驗收正式 Q8 雙卡執行，再逐組驗收第 02 章的混合量化版本。各類權重的來源及計算者見[模型分配](06-model-placement.md)。

## Tiny Qwen4 固定輸入與執行順序

以 `tiny-qwen4-v1` 作為第一個外部權重測試。先讀 [Tiny 測試順序](../architecture.md#tiny-qwen4-測試順序)和第 02 章固定版本。T00–T09 是 P0、P1 內的測試步驟，沿用 M1–M6 等原有驗收編號。原 52 列合成測例繼續獨立檢查算術。下文兩片、40 層與 F05 適用已登錄的正式版本。Q8 專屬的來源、位移與成本須按 Q02、Q03、Q06 替換，Tiny 依本節及各章同名專節覆寫模型參數。

**共同條件。** 單一文字序列、位置從 0 起，直接給整數 ID，無模板、媒體、自動 BOS、填補、前綴命中、草稿、圖重播或自動降級。先讀 BF16 原值，浮點權重展開 FP32 計算，I64 原值保留，狀態、logits、跨卡及遠端輸入均 FP32。固定嚴格 slot 次序、全列 FFN。每票要求末列 logits，另開全列診斷組逐位置比對。只改一項時保留其他設定，特別記錄任何被迫改變的算子。

| 案例 | 輸入、動作 | 應驗結果 |
| --- | --- | --- |
| tiny-one | [42]，T=1，僅觀察 | 一次 forward，末列 248,320 個有限 logits，無輸出序號 |
| tiny-ple | [7,0,42]，T=3，整段及 2+1 | 第 1 層消費端在最後一列取第 06 章指定 16 個值 |
| tiny-replay | I=32、F=8、T=40、C=8，使用下列公式 | 提示四票，前三票 observe，第 4 票起 force。共 11 次 forward、39 個已處理位置、8 個強制結果、7 次送回、尾端 705，sampled=0 |
| tiny-greedy | 同 32 個提示，C=8、T=40，最多 8 次取樣、F=0 | 第 n 次停止時共 4+n−1 次 forward，位置 32+n−1。最後一項待送回，停止 ID 計數。兩個停止 ID 各注入第 1、4、8 次，另跑八次均未停止 |
| tiny-long | T=4,224、C=512，沿用 F05 合成 4,096+128 強制續段 | 135 次 forward，4,223 個位置。另以第 05 章的短常駐策略驗外移。不計入自然滿長 |

`id[t]=(17×t+42) mod 8192`，分別取 [0,32)、[32,40)。依 F05 的 uint32 小端串接，SHA-256 依序為 `a75876c9ea17f26afb8d50a2e7f9910e1024f1facf2f7e221205095bf791edf8`、`6fa59fa6a42822fd812108f6f5f7e4380d7d6203589bf31cc1d0bc3b3ab4f392`。強制首項 586，末項 705，套用 X03。未授權的輸入、錯誤續段、T=39 必須在派票前拒絕。

**Tiny 的 ID 診斷。** 明確覆寫上游隨機取樣，採全詞表有限 logits 的貪婪 argmax，同分取低 ID。固定停止集合 {248044,248046}，不自動附加、不渲染輸出文字。只驗 ID、停止和計數，取樣記錄可為零可見 bytes。固定 ID 測試不得隱式啟動媒體處理。PLE 只用 248044 切斷前文。另測 N11 的人工 bytes 輸入，不以隨機輸出評價語意或首字速度。

### Y13 測試執行器

目前只有 `verify` 目標可由此介面執行。另有 [plan 預檢](../tiny-cpu.md#v0126-k06-短例驅動)，只讀清單、不帶 `--out`，不是整批執行命令。驗證用的 CPU 參考程式另見[獨立數值對照](../tiny-cpu.md#獨立數值對照)。`layerferry test tiny <目標> --suite <清單> --out <新目錄>` 將測試與一般推論隔離。`report` 必帶 `--resume <舊目錄>` 取得唯讀輸入，只在新目錄寫報告，不重跑。清單先鎖來源、參考建置、案例、各變體、必要性、資源上限、時限及預期錯誤。解析後列出依賴，拒絕重複鍵、循環、漏列和偷偷降級。測試注入器不得出現在正式計畫。

| 目標 | 前置與產物 |
| --- | --- |
| `verify`、`reference` | `verify` 只跑 T00 三檔與映射清單。`reference` 另跑 T01 的 A、B 參考包及原有合成結果 |
| `operators`、`cpu` | T01 → Y07 獨立算子 → T02 FP32 全圖 → `quant`（Y11 Tiny 組）。`cpu` 需全部通過 |
| `gpu`、`dual` | T02 → T03 單卡 → T04 雙卡。每段另驗目標裝置算子 |
| `experts`、`ple`、`kv` | 各從 T04 分支到 T05 的兩個比例、T06、T07-KV。`kv` 只授予單項，T07 彙整另驗 |
| `integration`、`mtp` | 前者按 Z10 執行所有可達格。後者只依賴 T07 彙整及草稿圖核對，可單獨排入必要前置 |
| `all`、`report` | all 排程所選範圍並執行 T09。report 唯讀驗證既有結果，不能產生缺失的試跑證據 |

**M1、M4、M6。** 每一格帶 `suite_id, case_id, variant_id, batch_id, attempt, run_id`，完整格由第 07 章 Z11 定義。`--resume <舊目錄>` 只重用同清單、同建置、同上游摘要且驗封通過的完整格，實機仍重驗租約和預算，磁碟差異依 [K17 換位置後的續跑判定](07-runtime.md#k17-換位置後的續跑判定)。失敗、取消、未封存及相依者建立新嘗試。舊失敗保留，禁止從三次不同套件挑成功值。紀錄與退出碼見第 07 章。第一個開發範圍僅 `verify`，見[最小清單](../start-plan.md#第一份測試清單)。

T01 起的測試輸入及可觸發的動作依 [K06 測試驅動與注入權限](08-verification.md#k06-測試驅動與注入權限)。實機測例驗證的是原建置的運算與事件，不能由驅動器填入成功。獨立的 `test tiny verify` 只接受最小清單，拒絕注入欄位、`--resume` 及未交付的目標。

**Y03、Y04 切票。** 單純觀察用零輸出額度，強制續段另走 X03。tiny-replay 的 11 票僅適用 C=8。切成 C=1、4、8、32 時分別有 39、15、11、8 票，全部處理 39 列。換 C 時按絕對位置比對交集，全列組補齊其餘位置。診斷列只觀察，僅原訂動作列可取樣或強制。KV 邊界組按第 05 章逐票提交，不能用微批次取代。

### Z10 可獨立執行的測試節點

**M1、M6、R2、V4。** 指定單一目標時先展開必要前置，再驗既有證據或依序排程。未申請的選配不自動執行。`all` 依清單的 `scope` 評估。`report` 僅讀封存結果，先重驗原始套件的所有批次，包括失敗紀錄。個別命令的成功只限所選目標。T09 讀取既有節點狀態，即使不完整仍能出報告。

| 節點 | 直接依賴 | 用途 |
| --- | --- | --- |
| T05-75、T05-50 | 各自只需 T04 | 比例失敗互不阻塞。`experts` 要兩者通過 |
| T06、T07-KV | 各自只需 T04 | 分別驗磁碟和 Y04 全部單項，T07-KV 也含長例與回復 |
| T07-Disk-KV | Y10 的 100% 磁碟單項格及外移單項格，分別依賴 T06、T07-KV 和同票基準 | 固定 100% GPU、direct、old_pages，亦為 Y10 的一格 |
| T07-Complete | T07-KV、T07-Disk-KV | 唯讀彙整兩者。T05 失敗仍可完成 |
| T08 | T07-Complete 及已確認的 Tiny 草稿圖 | 選配，不等待兩種 CPU 比例或全矩陣 |
| integration | 依第 07 章展開 12 格，另檢查兩個三項全開組的故障測例 | 缺少一格也要報其餘格及受阻原因 |
| T09 | 所選範圍的結果清單 | 工作站要求 T07-Complete 與 integration，不能以單次子命令成功替代 |

隔離裝置實驗依 [CPU 實驗基準](../tiny-cpu.md#v0134-cpu-實驗基準) 單獨判定，不屬 T03 或正式候選，不得接管推論命令。

T00 使用本機三檔、對照 CSV、最小清單和離線驗證器。`scope=verify` 首批只接受 `verify`。擴充後，`scope=cpu` 的 `all` 要求 T00（同一節點的兩次驗檔）、T01、T02 和 T09，`scope=workstation` 另需 T03–T07、聯測及收尾。T01 另需 Y12。T03 以 T02 全部通過為前置，T04 需要 T03。`quant` 單跑只展開到 T02 的 FP32 子節點再量化，不能回呼 `cpu` 造成循環。候選全圖、正式模型與測速不得成為建立參考的前置。沒有 GPU 時能完整執行 CPU 範圍，Y02 的 GPU 子例與 T05 真實派送延到對應節點。

## 1. 目錄與依賴方向

**技術決策。** 一個 Cargo package `layerferry`，含 Rust 函式庫與同名 CLI，Edition 2024、`x86_64-pc-windows-msvc`。預設功能為空，Rust CPU 可以驗檔、試算與跑 Tiny。`cuda` 僅為同一引擎增加 NVIDIA 運算與傳輸。只保留這兩種建置，沒有可替換的引擎介面、外掛發現或外部執行器。單卡、雙卡與 CPU 專家是同一份計畫的不同工作分配。

Rust 負責權重索引、Qwen4 文字計算圖、CPU 算子、規劃、調度與唯一的狀態提交。GPU 由 Rust 經 cudarc 呼叫 CUDA Driver API 及 cuBLAS，專用算子寫在 `.cu`，由 nvcc 預編譯成 `sm_75` 的 cubin，詳見[建置流程](07-runtime.md#rust-與-cuda-建置)。Python、PyTorch 與 Transformers 留在獨立測試程序。Strata、llama.cpp 及 GGML 的引用只說明設計來源、格式或外部量測。產品不連結、不啟動也不探測這些引擎。

```text
LayerFerry/
├─ .gitignore                    排除本機權重與建置產物
├─ models/                       預設唯讀模型根，可指定其他磁碟
│  ├─ Tiny-Qwen4/                固定三檔，僅供測試
│  └─ Qwen4-35B-A3B/
│     ├─ UD-Q8_K_XL/             本機基準第一片
│     ├─ UD-Q6_K_XL/             各發行版本各有一個目錄
│     ├─ UD-Q4_K_M/              其他名稱依第 02 章
│     └─ shared/                 可共用的 PLE 第二片
├─ Cargo.toml、Cargo.lock        套件版本、相依與 cuda 功能
├─ rust-toolchain.toml           固定 rustc、Cargo 與目標
├─ build.rs                      T03 起只在 cuda 建置驗工具並產生 cubin
├─ cuda/                         Qwen4 專用 .cu 核心與參數布局
├─ src/
│  ├─ lib.rs、main.rs、cli/      Rust 入口、組態、結束碼與輸出
│  ├─ contract/                  錯誤、識別、唯讀描述、資源與票號
│  ├─ model/                     模型索引、來源驗證與詞表
│  │  ├─ catalog/                探索、選取和來源清單
│  │  ├─ gguf/                   正式分片與張量視圖
│  │  └─ quant/                  區塊格式與布局約束
│  ├─ qwen4/                     四路殘差、PLE、GDN、QSA、MoE 與輸出頭
│  ├─ cpu/                       純量 FP32 與受檢查的向量化
│  │  └─ quant/                  按格式解碼
│  ├─ cuda/                      裝置執行緒、Driver、cuBLAS、核心與事件
│  ├─ storage/                   檔案租約、Windows I/O、列快取與取消
│  ├─ hardware/                  裝置快照與拓撲
│  ├─ planner/                   放置搜尋與逐池驗算
│  ├─ experts/                   專家所有權與派送
│  ├─ context/                   序列狀態、KV 頁與回復
│  ├─ runtime/                   啟動、請求、取樣與排空
│  └─ telemetry/                 清單、事件與證據
├─ tests/
│  ├─ offline.rs、cases/         Cargo 離線測試入口與分組
│  ├─ verify.ps1                 T00 實機驗檔的外部監看
│  ├─ fixtures/                  可公開的合成描述和反例
│  ├─ support/                   測試專用假鐘、事件和裝置快照
│  ├─ reference/                 隔離 Python 參考與驗證資料
│  └─ workstation.rs、device/    實體 GPU 與磁碟整合測試
├─ target/                       本機產物，分 cpu/ 和 gpu/
├─ docs/
│  ├─ design/                    八章契約與驗收
│  └─ 研究、索引、開工計畫與 CSV
└─ README.md、AGENTS.md、MEMORY.md
```

以上是分階段建立的目標，權重及產物由本機提供。`models/` 只放資料，`src/model/` 管理來源讀取與驗證，`src/qwen4/` 決定運算。`cuda/` 放裝置原始碼，`src/cuda/` 放 Rust 呼叫與所有權管理。T00 的最小集合見[開工計畫](../start-plan.md)。正式執行路徑不接受測試替身或測試注入參數。

| 建置單元 | 可以依賴 | 不得承擔的責任 |
| --- | --- | --- |
| 契約、模型索引、規劃器 | 契約只用基礎型別。索引使用受控的唯讀介面，規劃器接收不可變描述與快照 | 啟動 GPU、讀環境決定配置、直接呼叫模型 |
| cpu、cuda、storage | 契約、平台、各自持有的資源與已核定的描述 | 決定模型拓撲、縮短上下文、改變放置或自行提交結果 |
| qwen4、執行期 | 固定算子、計畫、狀態與派送 | 從磁碟載入其他引擎、混用兩份可變序列狀態 |
| CLI、工具、遙測 | 公開介面或事件結構 | 保存即將失效的張量指標、重做模型運算 |

### S01 專案目錄與模組邊界

**M1–M6。** 以下各章的檔名、首次需要的階段與測試歸屬是開工規劃。T00–T09 沿用 Tiny 流程。表中的 P0 指正式權重的獨立預檢，P2–P5 依總覽放行。7a–7e 指[量化擴充批次](../start-plan.md#各量化版本的開工順序)。某階段第一次需要該檔案時才建立最小可驗內容。並列檔名按說明順序分工。若正式 P0 的獨立項提前開工，先取其實際需要的共用檔案，例如 Q8-A 的區塊描述與純量解碼。這不會提前核發 Tiny 或整模驗收。

#### 專案與建置邊界

- 依 [Cargo 套件布局](https://doc.rust-lang.org/cargo/guide/project-layout.html)維持一個套件。`src/lib.rs` 宣告模組並公開 CLI 入口和必要的型別化檢查介面。`src/main.rs` 只傳入參數、取得程序位置、接收退出碼，不重複宣告函式庫的模組。`src/` 下每個 Rust 子目錄採一份 `mod.rs` 登記子模組和最小可見介面，不同時建立同名的同層 `.rs`。參考 [Rust 模組路徑](https://doc.rust-lang.org/reference/items/modules.html)。演算法放具名檔，跨模組預設限制在套件函式庫內。
- `Cargo.toml`、`Cargo.lock`、`rust-toolchain.toml` 在 T00 固定依賴及工具鏈。`build.rs` 在 T03 才加入。二進位、建置暫存與 cubin 依 [S07 建置與模型生命週期](07-runtime.md#s07-建置與模型生命週期) 處理。權重、測試清單、參考輸出、在途記錄不可編進發布檔。可編入的資料限必要的版本描述、固定摘要及核心產物。
- T00 首次放入本機資料前，已於根 `.gitignore` 排除 `/models/`、`/target/`、`*.gguf`、`*.safetensors`。同時檢查索引與發布包，禁止打包真實權重、使用者清單和私有報告。[Git 忽略規則](https://git-scm.com/docs/gitignore)不影響已追蹤檔案。離線反例以短描述在外部測試暫存目錄產生。`models/` 內沒有需要追蹤的占位檔。
- `docs/architecture.md` 管總覽與跨章路徑，`docs/design/` 各章管理下表對應的檔案。`docs/start-plan.md` 管交付順序。`research.md`、`strata-audit.md`、`qwen4-workstation.md` 及同目錄 CSV 管研究證據，不作執行時登錄資料。根 README 說明使用範圍，AGENTS 和 MEMORY 保存工程規範及已驗知識。

#### 入口與共用型別

| `src/` 內的檔案 | 首次需要 | 責任與交付 | 驗收 |
| --- | --- | --- | --- |
| `main.rs`、`lib.rs` | T00 | 程序入口與函式庫邊界。公開操作回傳結構化結果，不能讓函式庫直接結束程序 | M1、M6 |
| `cli/args.rs`、`cli/suite.rs` | T00 | 解析命令與顯式參數，驗 Y13 測試清單、重複鍵及作用域 | M1、M4 |
| `cli/roots.rs` | T00 | 核對執行檔及禁止寫入的範圍，按 K01 固定唯一的 Tiny 來源與外部輸出 | M1、L2 |
| `cli/verify.rs` | T00 | 持有驗檔期限及取消決策，組合 inspect、verify 與暫存。待來源排空後交給遙測封存 | M1、L5 |
| `cli/test.rs` | T01 | 依 K06 展開 Z10 的測試依賴、隔離參考和限定的測試動作，T02 起依 T09 加入所選範圍的整批彙整及續跑 | M4、V2 |
| `cli/config.rs`、`cli/commands.rs` | P0 | 合併正式組態並保留來源，分派列舉、雙片驗證、快照試算及後續執行命令 | M1、M6 |
| `contract/error.rs`、`contract/range.rs` | T00 | F11 分類與首因，受檢查的位移、大小與區間 | M1、L3 |
| `contract/identity.rs`、`contract/source.rs` | T00 | N09 編碼及內容身分，來源角色、檔案觀測、Qwen4Spec 及 TensorEncoding 共用欄位。由 model 建立實值 | M1、L5 |
| `contract/event.rs` | T00 | 定義證據事件與缺值。寫檔和計時留在遙測模組 | M4、R7 |
| `contract/op.rs`、`contract/resource.rs` | T02 | 算子形狀與轉型描述，資源池、租約及事件序號 | B1、D1 |
| `contract/ticket.rs`、`contract/rows.rs` | T02 | 請求、序列與唯一票號，輸入列及輸出列映射。完成和取消都核對相同身分 | M4、C1 |

#### 依賴規則

| 呼叫端 | 可以直接使用的專案模組 | 邊界 |
| --- | --- | --- |
| `contract` | 無 | 共同型別不持有 CUDA、Windows 或執行期物件 |
| `storage`、`cpu`、`cuda` | `contract` | 各持有自身資源。事件從上層傳入。解碼器接收已驗區塊描述 |
| `telemetry` | `contract, storage` | 只透過核對過的輸出位置寫入，無權開啟模型資料或改動計畫 |
| `model`、`hardware` | `model` 用 `contract, storage`。`hardware` 用 `contract, cpu` 和已啟用的 `cuda` | 模型檢查不連動裝置初始化。純快照試算走資料輸入 |
| `planner`、`experts`、`context` | `contract` | 只處理描述、工作及狀態。透過票與事件協調，不互相取得提交權 |
| `qwen4` | `contract, model, experts, context` | 讀取已驗視圖，產生算子、成本及下一批工作。不可繞過 runtime 自行開檔或發布狀態 |
| `runtime` | 上述全部 | 組合實際的工作者、計畫和租約，按事件推進計算圖。`cuda` 僅在功能啟用時可達 |
| `cli` | `contract, model, telemetry`、`storage` 的路徑檢查及已交付的 `runtime` | T00 只進驗檔流程。組態、測試與正式執行分入口，不直接控制裝置 |

表中的依賴指專案內 Rust 模組的引用。描述型別由 `contract` 定義，實體資源留在其擁有者。例如 `runtime` 按模型視圖取已驗的檔案租約和表描述交給 `storage`，由 `qwen4` 提供布局給 `planner`。下文呼叫簡記描述整體操作，不能據此增加反向引用。每次新增模組都要檢查循環、非預期公開型別、測試程式進入正式建置，以及 CPU 建置觸及 CUDA 的情形。

### Rust 所有權邊界

- `ModelSpec` 持有唯讀來源。`verify` 消耗檢查結果並交出 `VerifiedModel`，來源與只讀權重可用 `Arc` 共用。`ValidatedPlan`、`StepTicket` 與提交權不可複製。`commit` 或 `abort` 消耗同一張票，只有序列擁有者可更改已提交版本。
- 工作佇列只傳有界描述、資源租約和識別碼。CUDA context、stream、事件、指標及 cuBLAS handle 留在所屬裝置工作者。每筆在途紀錄保留最後讀者需要的引用。Rust 的 `Drop` 只歸還已完成的資源，在途者須交由原工作者排空，不能因取消或引用數歸零就認定硬體完成。
- 非安全操作限於 Win32 I/O、CPU 指令集與 CUDA 封裝。每個 `unsafe` 區塊說明長度、對齊、別名、執行緒、存活期及完成條件。上層只使用有檢查的 Rust 介面。不得為了跨執行緒搬動原始指標而無條件標示 `Send/Sync`。各層錯誤保留原始代碼，禁止 panic 穿過外部函式邊界。

### Qwen4 計算圖的運算分工

T02 用 Rust 純量依序完成整張圖。T03 起先用一般串流與明確事件，不要求 CUDA Graph。圖中每站固定讀取的權重視圖、輸入列映射、型別、工作區、裝置與最後使用事件。由 `qwen4` 排定順序，`cpu` 及 `cuda` 只執行指定的運算。

| 運算 | GPU 計畫的首條路徑 | Rust 持有的資料與驗證 |
| --- | --- | --- |
| 輸入、嵌入與 PLE | 首卡取嵌入。消費卡解碼按頭排列的列，再做投影、門控與卷積 | 驗 ID、分隔、分片與列號。`storage` 從 RAM 或磁碟交出 `PackedRows`，不得默默載入整張磁碟表 |
| 共用投影與輸出頭 | 連續浮點矩陣用 cuBLAS。量化來源先分塊解碼，依核准布局投影。末卡只交付要求的 logits 列 | 驗軸序、尺度、實際計算列與輸出列。依第 04 章驗非方矩陣，依 N08 驗暫存峰值 |
| 四路殘差、正規化與位置 | 專用核心依序混合、正規化、旋轉與注入，保留四路資料 | 驗有效 gamma、旋轉位置、資料步幅與 N03 的轉型位置 |
| GDN 與 QSA | 分別執行卷積與循環更新，或索引、區塊選取、KV 收集及注意力。首輪按邏輯順序保留狀態 | `context` 管理本票私有狀態、舊頁回讀與發布權。依 Y07 比逐列和分塊結果 |
| MoE 與交付 | 在層擁有者計算路由、共享分支及合併。本地專家在該卡執行，混合組把指定專家交給 CPU | `experts` 核對八個 slot 和完成遮罩。`runtime` 依輸出政策取樣，`context` 在最後讀寫完成後提交 |

這是實作優先序。每個融合、向量化、圖重播或變更精度的候選都要先通過[逐站數值對照](08-verification.md#rust-與-cuda-的交叉驗證)，再獨立量測。

### Q01 量化輸入與共用計算圖

**M1、M2、M4、M6。** 同一套 `Qwen4Spec` 決定層次、張量角色、GDN／QSA 排列、PLE 和 256 選 8 路由。每個已登錄發行版本另有一組檔案與編碼約束。換量化後重建來源視圖、成本及算子選擇，保留相同的圖與序列協議。首批擴充限於 [Q02 八組雙片 GGUF](02-gguf.md#q02-分片與量化區塊)。不增加外部推論引擎、量化器或新模型架構。

| 負責模組 | 傳出的資料 | 接收端要驗的條件 |
| --- | --- | --- |
| `model/quant` | 唯讀 `TensorEncoding`，含父張量名、角色、分片、原始代碼、各軸、區塊元素與 bytes、列距、專家距及來源區間 | `model` 逐項核對實際目錄。浮點以單元素區塊表示。非專家沒有專家距。子視圖繼承父編碼及區間限制 |
| `qwen4`、`planner` | 每次造訪的輸入視圖、算子、解碼目的型別、裝置、分塊形狀、常駐與暫存區間 | [Q03](03-placement.md#q03-混合精度容量帳) 逐投影計價，按 [Q04](04-experts.md#q04-混合投影與解碼派送) 查完整運算路徑 |
| `cpu/quant`、`cuda` | Rust 純量參照值，或由 Rust 排程的 CUDA 解碼、投影與完成事件 | 解碼器只收已核對的有限區間。工作者核對描述與實際緩衝，不自行改格式或改裝置 |
| `storage`、`context` | 原編碼的 PLE 列及序列私有狀態 | [Q06](06-model-placement.md#q06-多格式磁碟查表) 驗每列長度及解碼位置，[Q05](05-context.md#q05-權重版本與序列隔離) 驗使用者與存活期 |
| `runtime`、測試端 | 分片與布局摘要、逐項能力、預算、探測及誤差證據 | [Q07](07-runtime.md#q07-建置探測與失敗處置) 禁止缺項啟動，[Q08](08-verification.md#q08-分級驗收與數值對照) 逐版本授予已驗範圍 |

`profile` 鎖定所需的規格與有序角色。`entry` 定位模型庫內的實際副本。`Q4`、`Q6` 和 `general.file_type` 只可作搜尋提示。首輪不提供覆寫位寬的開關。`inspect` 可在未授權執行時列出逐角色型別、未知代碼、缺失分片與受影響的算子。`plan` 只對明確選定的版本作容量試算，`run` 與 `bench` 必須核對同一組正式身分。變更版本要重新提交來源。不得因預算不足而挑選另一版，也不得把其中幾層改用其他模型的權重。

## 2. 共享資料與生命週期

所有範圍採零起算的半開區間 `[begin,end)`。尺寸與檔案位置為受檢查的無號 64 位整數，差額允許負值，時間採單調時鐘的整數 ns。JSON 使用 UTF-8，超過精確可互換整數範圍的欄位一律以十進位字串保存。未取得的量測值使用 `null` 並附原因，見[錯誤處置與缺值](#f11-錯誤處置與缺值)。

| 契約 | 必要內容 | 建立者與有效期 |
| --- | --- | --- |
| `CatalogSnapshot` | 根身分、程序內掃描代次、完整性、排序後的條目及各項首因 | model 只保留有界中繼資料。單一目標也能直接定位，無須先讀完整模型庫 |
| `SelectedSource` | 入口模式、來源根、可用的目錄觀測、profile、角色路徑及預期摘要 | model 依 [S02 模型目錄與版本選取](02-gguf.md#s02-模型目錄與版本選取) 建立。開檔時重新核對，不能直接用於執行 |
| `ModelSpec` | 分片角色、檔案租約及暫時識別、張量視圖，內含 `Qwen4Spec` 的幾何、輸入規則、最高位置與必要算子 | model。檢查後唯讀，底層檔案租約保持到最後一個映射釋放 |
| `WeightGroup` | 角色、檔案區間、最小可切分單位、使用層、讀取時機與允許位置 | model 依架構建立。planner 決定常駐及計算位置，實際分配由 CPU 與 CUDA 工作者回報 |
| `ReadTicket` | 請求代次、epoch、實體讀取代次、輸入身分、列號、來源區段、目的緩衝、讀者與完成事件 | storage 持有至 I/O 排空，消費端再持有結果至最後傳輸完成。預取無權提交序列 |
| `HardwareSnapshot` | 取樣時間、裝置 ID、顯存與 RAM 可用量、處理器群組、雙向傳輸能力、校準識別 | hardware。只供一次規劃，載入前重取動態預算 |
| `ExecutionCaps` | 固定建置與裝置實測的 Qwen4 算子、資料型別、布局、形狀、傳輸、狀態與取消能力 | runtime。更換建置、驅動或裝置即重驗相依項目 |
| `RunSpec` | 目標位置上限、每塊輸入上限、裝置順序、預留、KV 編碼與常駐策略、專家容量目標及 CPU 許可、驗收模式 | CLI 完成合併後凍結，將使用者硬限制與偏好分欄 |
| `PlacementPlan` | 上述輸入識別、逐層擁有者、專家表、逐池峰值、傳輸路徑、狀態布局、邏輯轉型表、診斷上限、限制與選擇理由 | planner。載入前不可變，實際配置不同需另立計畫 |
| `LoadedModel` | 計畫、實際放置、已配置的池、檔案租約、裝置工作者 | `runtime::Engine` 持有。最後一個請求及非同步工作結束後才可銷毀 |
| `RequestRecord` | `RequestKey`、取消旗標、絕對期限、目前階段、槽位綁定、交付帳與終態 | engine 從成功接收到回執到期，入槽時沿用同一物件 |
| `Sequence` | 請求記錄、`sequence_id, epoch, sequence_version`、已提交位置、尾端種類、狀態及配額 | 一個請求一個運算寫入者。重用槽位前增加 epoch，交付端有獨立進度 |
| `StepTicket` | `RequestKey, sequence_id, epoch, sequence_version, step_id, [begin,end)`、輸出列與動作、映射、預留頁與事件 | 每票只能提交或中止一次。交付者更新 `delivery_revision` 不會使票過期 |

儲存的計畫以 `schema=1` 識別本文件格式，與產品版本分離。目錄試算使用[暫時識別](02-gguf.md#f07-模型身分與試算升級)。正式模型識別取有序檔案角色、完整內容摘要、輸入契約及架構描述摘要。計畫識別再納入 Rust 執行檔與已啟用的 CUDA 產物、可用裝置、布局、實際選項和放置結果，依[候選同分與計畫識別](03-placement.md#n09-候選同分與計畫識別)固定欄位次序。各欄以型別和長度區隔，動態時間、路徑別名和顯示名稱不參與身分。相同權重但模板不同會產生不同輸入識別。舊計畫重用前須重新驗算預算，未知 schema 拒絕讀取。

## 3. 介面與控制權

下列以簡記表示 Rust 模組呼叫與資料流，省略借用標記。`Engine` 屬於 `runtime`。`Engine.load` 在消耗單次許可後於內部呼叫 `Qwen4Graph.bind(plan)`，失敗時釋放已接手的資源。`forward` 和 `dispatch` 借用票的工作範圍，提交權留在序列擁有者。所有可能失敗的呼叫回傳 `Result<T,Error>`。同步回傳成功只涵蓋本次呼叫承諾的範圍，例如提交工作成功仍須等待完成事件。

```text
Catalog.scan(root, limits)                     → CatalogSnapshot
Catalog.select(selector, observations)         → SelectedSource
ModelReader.inspect(selected_source, limits)    → ModelSpec
ModelReader.verify(spec, expected_digests)      → VerifiedModel
DeviceProbe.snapshot(device_ids)               → HardwareSnapshot
ExecutionCaps.probe(model, devices)             → ExecutionCaps
Qwen4Graph.layout(model, candidate)             → LayoutCosts
Planner.solve(model, snapshot, caps, run)       → PlanReport[]
Planner.materialize(winner, verified_model)    → PlacementPlan
Planner.validate(plan, model, snapshot, caps)   → ValidatedPlan
Engine.load(verified_model, validated_plan)     → LoadedModel + ActualPlacement
RowStore.open(verified_model, table_plan)      → RowStore
RowStore.issue(scope, ordered_row_ids)         → ReadTicket
RowStore.collect(read_ticket)                  → PackedRows
RowStore.cancel_and_drain(read_ticket)         → DrainReport
Engine.accept(request)                         → RequestKey
Engine.admit(loaded, key)                      → Sequence
Context.begin(sequence, token_range, row_spec) → StepTicket
Qwen4Graph.forward(loaded, ticket, token_ids)   → Completion
ExpertDispatcher.dispatch(ticket, visit, rows) → LayerCompletion
Context.commit(ticket, completion)             → CommittedStep
Context.abort(ticket, cause)                   → AbortResult
Context.sample(sequence, sequence_version, logits_lease) → CommittedSample
Engine.cancel(key)                             → CancelReceipt
Engine.close()                                 → DrainReport
```

`Qwen4Graph.layout` 是純查詢。規劃器取得候選布局的成本函式，不持有可執行的裝置物件。`Completion` 包含各層完成事件、實際列映射、錯誤來源和輸出租約。執行期等完成並驗證後才可提交。結束時先停收新工作，排空傳輸、算子與 CPU 工作池，再回收狀態、模型和映射。

[選配草稿驗證](05-context.md#n12-草稿驗證與狀態對齊)沿用同一組介面。驗證票的 `RowSpec` 另附 `verify_group, baseline_version, proposal_ids, hidden_row_ids`，回傳含基線來源與逐列主模型結果的 Completion。只允許一次原子發布接受前綴與取樣結果，部分接受時依 N12 換票。不得把提議本身送入交付佇列。

正式模型庫可先 `scan` 再 `select`。明選目錄只觀測指定路徑和必要的同層名稱。平放的獨立清單直接解析指定檔名。T00 的 `cli/roots.rs` 固定位置，再由 `model/reader.rs` 依內建三檔規格建立相同的 `SelectedSource`，無須引入 `catalog/`。以上入口都必須經過 `inspect`。

| 交接 | 成功條件 | 失敗時誰負責 |
| --- | --- | --- |
| `inspect → verify → load` | 同一組檔案與目錄、內容摘要相符、驗算過的計畫引用同一模型 | model 關閉未交接的檔案。engine 回收已經接手的配置 |
| `accept → admit → begin` | [接收與入槽的原子操作](07-runtime.md#n14-接收與入槽的原子操作)先取得名額與身分，排隊起算期限。入場渲染分詞或驗固定 ID，驗算預算及[歷史長度與能力範圍](07-runtime.md#n06-歷史長度與能力範圍)後才授權對應的票 | 接收失敗不留下活躍鍵。接受後拒絕入槽或取消，engine 在原記錄結案並歸還額度 |
| `begin → forward` | token 數恰為 end−begin，輸入版本與票號一致，未取消。每個步驟即使重試也使用新 step_id | 尚未排程的錯誤同步回傳。已送出的工作須回傳可排空的事件 |
| `forward → commit / abort` | `CommittedStep` 回傳新運算版本、已提交位置、動作類別、可選結果及終止理由。`AbortResult` 回傳保留的舊版本或隔離狀態 | context 在排空後回收私有狀態，engine 決定是否可重放 |
| `restore → sample` | 僅限[已有已驗證 logits](05-context.md#f15-精確命中後取樣)的已提交版本。`CommittedSample` 回傳新版本、輸出序號和原位置 | 競爭失敗不推進位置、不消耗取樣配額，不重發已提交的輸出 |

| 操作 | 執行範圍 | 邊界 |
| --- | --- | --- |
| `inspect --list` | 只讀模型庫的目錄、檔案屬性和來源清單 | 不開 GPU、不讀張量、不核發模型身分 |
| `inspect`、`plan` | 指定一組來源後，以 Rust 讀目錄、按要求驗檔或以明確快照試算 | 不初始化 CUDA，試算無載入許可 |
| `test tiny` | 依目標核對來源、CPU 參考、Rust 與 CUDA 運算 | 僅核發所選範圍。CPU 結果不能授權 GPU |
| `run`、`bench` | 依已驗證的 Qwen4 計畫逐層執行，記錄實體配置與事件 | 要求 CUDA 卻未編入、能力不足或缺證據時明確拒絕，禁止換成 CPU 整模執行 |

能力按項目回報 `supported / unsupported / unknown`，至少包括 `explicit_splits, vocab_load, text_tokenize, fixed_ids, logits, output_row_mapping, exact_layers, external_lookup_rows, skip_full_table_load, direct_read, buffered_read, expert_dispatch, external_pages, state_restore, sample_from_logits, draft_hidden_rows, draft_sync, device_events`。有原始碼、符號或參數只算候選，需記錄對應驗證才可改為 supported。P0 的執行探測由隔離測試程序對指定 Rust 建置做載入與小輸入檢查，保存版本、輸入與結果。正式執行只能使用已確認的必要能力。P2 驗收要求可證明層區間與傳輸，P3 混合組要求實際 CPU 與 GPU 工作證據，P4 需有跨卡還原測試。

### 控制範圍和對帳

每次啟動建立 [RunManifest](07-runtime.md)，先凍結硬限制，再套用能力。按當次啟用的功能判定。P2 固定 A 要求 `explicit_splits, vocab_load, text_tokenize, fixed_ids, logits, exact_layers, output_row_mapping, device_events`，再依查表方式套用下表。Rust 詞表識別、原文分詞與固定 ID 分別驗證，見[第 02 章](02-gguf.md#固定輸入識別的重算方式)。P3 的混合組與策略 B 須有 `expert_dispatch`。P4 依功能分別要求 `external_pages`、`state_restore` 和 `sample_from_logits`。未支援最後一項時只可回到較早的完整狀態重算。選配 MTP 另驗 `draft_hidden_rows, draft_sync`、逐列 logits 與接受前綴還原。P0 的探測結果可為 unknown，正式模式缺任何必要項均拒絕。外部對照不授予引擎能力。草稿入場另驗 [X12 草稿全拒絕的能力檢查](05-context.md#x12-草稿全拒絕的能力檢查)。

- `Qwen4Graph.bind(plan)` 把已核准的層區間、輸出頭、專家擁有者、轉型及取列策略綁到固定算子。缺任一必要算子即報 `CAPABILITY`。[Strata 的啟動紀錄](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/run_manifest.hpp#L1-L9)與[派送計數](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/dispatch_stats.hpp#L1-L8)分別啟發配置和實際運算兩份證據。
- `Engine.load` 後先比較 `planned_device / allocated_device`、常駐型別、實體區間和副本。在私有測試序列跑最短路徑，收集 `executed_device, kernel, input_rows, output_rows, bytes, fallback_reason`。能在載入時判定的錯誤須在 Ready 前拒絕。只在特定形狀出現的偏差最晚在該步提交前拒絕，註銷該能力紀錄。探測序列清空後才接正式請求。
- 回報區分模型、請求與步驟。共用資料按 `allocation_id` 去重，事件另有 `event_id, dependency_ids, stream_id, plan_id`。只有匯總數據時逐項量測填 `null` 並附 `aggregate_only`，不能拿期望值填補。

**外部比例反例。** 對原始 41 層含一個 NextN 的兩片，b11941 [讀取全部層](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-model.cpp#L1409-L1412)，[全卸載另計輸出位置](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-model.cpp#L2445-L2447)。指定層分割、`n_gpu_layers=-1`、比例 a:b、無自動調整與覆寫時，[分配函式](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-model.cpp#L1660-L1710)把 `i / 42 < a / (a+b)` 的位置給首卡。只數主層 0–39，1:1 得 21+19，21:19 得 23+17，20:22 才是 20+20 的探測候選。省略比例時按可用顯存。輸入層預設指定 CPU，因此仍須另驗 embedding。上例只解釋外部數據。LayerFerry 直接按 cut、卡序及角色配置，不把比例翻成層數。M2／M3 核對實體配置與執行事件。

### F01 受控查表能力

`Engine.load` 對啟用的外部表呼叫 `RowStore.open`，模型結束時排空讀取再關閉來源。`scope` 包含模型、請求、epoch、token 範圍與輸入識別。qwen4 依 model 的常數計算列號，storage 只處理已驗證的檔案區間，`PackedRows` 附 token 與頭的原始次序、型別、形狀及租約。前向運算在消費層之前收取結果。預取命中時先核對 scope，未命中則用當前 ticket 的輸入重求。受控讀取須先完成 [X05 正式開檔與探測交接](07-runtime.md#x05-正式開檔與探測交接)，驗證票依 [X11 草稿驗證的私有查表](06-model-placement.md#x11-草稿驗證的私有查表)。

能力值只取 `supported / unsupported / unknown`。同一條路徑的所有必要項都有相同條件下的通過證據才能放行。有一項不支援就拒絕，否則有缺項記為未知，僅可繼續隔離探測。不接受 `external_ple_rows` 單一開關作為證據。這些能力與 KV 的 `external_pages` 獨立。

| 模型與要求 | 同時成立的證據 | 由誰驗 |
| --- | --- | --- |
| T00 只檢查或合成測例無表 | 不啟動執行期查表，來源驗證仍照常 | model 驗描述。所有正式與 Tiny 規格缺 PLE 均拒絕 |
| 受控 `disk + direct` | `external_lookup_rows`、`skip_full_table_load`、`direct_read` | qwen4 驗列注入與原表零配置，storage 驗該檔案、位置、長度與緩衝對齊 |
| 受控 `disk + buffered` | 前兩項加 `buffered_read` | 重跑定位與短讀測試，分列系統快取 |
| `mapped` 或 `ram` | 另立對照計畫，驗證映射或整表容量與實際來源 | 只可計入對照組，不能通過 P2 磁碟條件 |

M3、W5、R2 對 direct 三項跑 27 種組合，只有全 supported 可放行。另驗舊旗標被拒、列注入正確但仍配置整表、明確 direct 僅有 buffered，以及同一檔案換讀取粒度。檔案支援不代表整條計算圖通過，載入後還要核對[實際副本與列內容](06-model-placement.md)。

## 4. 組態與一次請求

### 模型選取介面

以下是預定的命令參數。來源規則由 [S02 模型目錄與版本選取](02-gguf.md#s02-模型目錄與版本選取) 定義。`--config` 指定一份正式組態，`models_root` 是可省略的本機絕對路徑。`--entry` 只用於本次呼叫。`--account` 指定的集合只用於盤點，不建立活動模型。`--profile` 可供單獨檢查選擇精確規格，正式組態已有 profile 時兩者必須相等。

| 操作 | 接受的選取方式 | 遇到不一致時 |
| --- | --- | --- |
| `test tiny verify` | `--suite`、`--out` 與可選的 `--models-root`。自訂位置依 [K01](02-gguf.md#k01-開發版與可攜版的根判定) 指定 `--project-root`。只讀指定 Tiny 目錄 | 不接受正式組態、正式來源或任意相對目錄。T00 只交付這個入口 |
| `inspect --list` | 預設根或 `--models-root`。列舉也可顯示未登錄的家族 | 禁止夾帶 `--config`、`--entry`、`--profile`、`--source`、`--account`、`--verify`。完整性、單項狀態與結束碼分開 |
| `inspect --account <清單>` | 只收明列 entry 的本機盤點清單及可選 `--models-root`，依 [K15](03-placement.md#k15-庫內檔長與共用資格) 驗整組檔案 | 不接受其他選取鍵、`--config`、`--list` 或 `--verify`。不得默認讀完整個庫 |
| `inspect` | 正式版本用 `--entry`、確切 profile 或獨立 `--source`。單項預設只讀目錄，另給 `--verify` 依 [K11](02-gguf.md#k11-正式雙片的離線驗證) 驗完整內容 | 不能拿 Tiny 走正式流程。未登錄的項目只呈現可安全取得的資訊，禁止推論 |
| `plan`、`run`、`bench` | `--config` 內必有 profile。可明選 `--entry`、獨立 `--source`，或依 profile 唯一定位 | 配對與身分必須相符。`plan` 須另給 `--snapshot`。`run`、`bench` 禁用離線快照，重取現況 |

`--verify` 只接受一個正式 `inspect` 目標，不與 `--list` 或 `--snapshot` 混用。`--snapshot` 僅用於 [離線 plan](03-placement.md#k12-離線快照與規劃交接)。`--source` 選擇獨立清單時，正式組態不得另給 `models_root`，也不推導預設根。`--profile` 是檢查的選取或一致性約束，`plan/run/bench` 始終以 `--config` 的 profile 為準。

先查語法及互斥選項，再解析位置、核對候選數與分片，最後查內容、容量和執行能力。參數互斥或兩個明示的 profile 不同報 `OPTION_CONFLICT`，使用者提供的路徑格式不合法報 `INVALID_MODEL_PATH`。內部清單語法損壞報 `INVALID_HEADER`，角色、版本、相對位置或缺片不符報 `SHARD_MISMATCH`。發現多份副本時回報可選鍵，不用上次的成功紀錄選取。錯誤與測試外層結束碼分別依 F11 及第 07 章處理。

#### K03 未建立輸出時的錯誤

`cli/args.rs` 和 `cli/suite.rs` 先驗參數及清單，`cli/roots.rs` 再驗 [K01 開發版與可攜版的根判定](02-gguf.md#k01-開發版與可攜版的根判定) 與輸出邊界。依下表由上往下檢查，前一步拒絕就不嘗試後一步。這裡的退出碼指 `test tiny` 外層，開始執行後按[第 07 章](07-runtime.md#執行器證據與退出碼)合併。

| 最早失敗點 | 首因及外層退出碼 | 可留下的證據 |
| --- | --- | --- |
| 參數重複、互斥、`--suite` 讀不到或語法、欄位錯誤 | `INPUT/OPTION_CONFLICT`，2。讀不到時附底層代碼 | 僅標準錯誤，未開模型 |
| 來源位置格式錯、無從決定根 | `INPUT/INVALID_MODEL_PATH`，2 | 同上。選定根不存在另依 F11 處理 |
| `--out` 非新絕對目錄、重疊、經連結或建立前位置變動 | `INPUT/INVALID_OUTPUT_PATH`，2 | 同上。不得覆寫、補建父目錄或另找暫存位置 |
| 預檢通過後建立失敗、保護中斷、寫入或發布失敗 | `IO/WRITE_FAILED`，外層 4 | 立即停止寫出，保留安全位置已寫的片段。不得發布成功 |
| 已建立安全輸出，進入模型檢查 | F11 記內層。必要檔未備外層 3，正例發現錯檔外層 1 | 按 [K02 驗檔結案與證據發布](07-runtime.md#k02-驗檔結案與證據發布) 記失敗、缺件或實際通過 |

在可安全記錄前，只向標準錯誤輸出一行 UTF-8 JSON，欄位為 `phase, category, code, retryable, argument, component_index, native_code, suite_id, inner_exit, outer_exit, reason`。參數只記名稱，元件序號自 0 起。不抄原文、絕對路徑或憑證。尚未取得的值為 null，`reason` 說明原因。未進內層不得填 0，未形成合法清單不得杜撰 `suite_id`。由外部測試程序擷取該行及程序退出碼。清單和輸出同時錯誤先報清單，已執行的內層結果不得因後來寫出失敗被改寫。

### 正式組態範例

建議操作分為 `inspect`、`plan`、`run`、`bench`。優先序為明確參數、組態檔、已記錄的預設值。重複鍵、未知鍵、負長度、重複裝置和無法滿足的硬限制必須報錯。不設引擎選單。拒絕舊版頂層 `mode`、指定外部執行檔與模糊匹配模型。`weight_policy.ple.mode` 只指定 PLE 的儲存方式。下例是本機 Q8 的 P2 目標輸入，裝置名稱為測例別名，模型來源另見[分片清單](02-gguf.md)。

```json
{
  "schema": 1,
  "profile": "qwen4-35b-a3b-ud-q8",
  "device_order": ["gpu-a", "gpu-b"],
  "cut": 20,
  "gpu_reserve_bytes": [2147483648, 2147483648],
  "context_tokens": 4224,
  "chunk_tokens": 512,
  "kv_policy": "all",
  "kv_codec": "lf-kv-i8-v1",
  "page_tokens": 256,
  "index_type": "f32",
  "boundary_type": "f16",
  "output_rows": "last_per_chunk",
  "strategy": "A",
  "gpu_expert_percent": 100,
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

`profile` 必須與已驗來源清單完全相符。換用 Q02 的候選時保留相同組態結構，按新清單替換來源和 `profile`，沒有另設全域權重型別。明確給 `cut` 時不得改切點。`auto` 才進入候選搜尋。2 GiB 是每卡示例餘量，工作區需另計。`cpu_experts=false` 僅禁止 CPU 計算路由專家，CPU 仍負責列號、讀取與中轉。`weight_policy` 的儲存模式及快取大小見[第 06 章](06-model-placement.md)。首版只接受一個槽位。帶有媒體、草稿或多槽的輸入在沒有該能力時直接拒絕。CLI 預計把生成內容寫到標準輸出，診斷走標準錯誤，結構化報告送至另行指定的檔案。

### F05 雙卡基準與通過條件

`schema=1` 是設計格式。各版本獨立凍結來源、布局、能力與結果。上例是本機 Q8 測試設定的一部分，合併後須將下列各欄寫入同一份 [RunManifest](07-runtime.md)，缺欄就不產生可比較的 P2 結果。`all` 指常駐位置，編碼獨立固定。若每列從 1,056 改為 1,088 bytes，17 頁 × 256 × 5 層使每卡增加 696,320 bytes，須重新規劃。

| 凍結時點 | 必填內容 |
| --- | --- |
| 測試前 | 原始兩片有序摘要、輸入契約、Rust 建置、cubin 及 CUDA 相依 DLL、卡序 UUID、20+20、[跨裝置的精度邊界](04-experts.md#n03-跨裝置的精度邊界)、[輸出位置與診斷預算](03-placement.md#n08-輸出位置與診斷預算)、單槽、停用媒體、MTP、前綴與圖重播。保持主網路原編碼，記錄算子累加精度、FP32 logits 和狀態格式，轉換另組 |
| 規劃前 | 上例全部欄位、各卡上限與預留、主機實體與提交預留、固定頁上限、路徑、允許功能及六個正值期限。預算快照、探測與校準各有識別，載入前重查 |
| 入場前 | `case_id, input_kind, input_origin, input_ids_sha256, stop_ids, max_output_tokens, row_policy, expected_path`。保存每票 `output_row_ids` 的產生規則和各列動作，執行中另記實際清單。聊天另存渲染器、參數和模板摘要。自由生成用固定 ID、停止集合 {248046}、最多 128 個、無停止字串。重放另存續段摘要與強制數 |

**固定工作量。** `p2-replay-v1` 使用 `id[t]=(17×t+42) mod 8192`。提示取 `[0,4096)`，強制續段取 `[4096,4224)`。每個 ID 以 4 bytes 無號小端依序串接，不加長度，兩段 SHA-256 分別為 `bb366ac342982b9205a3963b188231a2061f94081c6469932ff4110bb6fc5e89` 及 `cad4a00d36f175913c039f4b8836fb9eb300817137d057840fb1c524b3c0c29d`。逐列先比對實際 logits 與貪婪 ID，依診斷預算保留證據。續段只有規定的 ID 可以推進重放，末個 ID 留在重放尾端。此組驗證工作量，不計入自然生成。

**自由生成。** `p2-greedy-v1` 先以相同提示跑貪婪解碼。另用 [L6 的文字與自然輸入](02-gguf.md)建立固定案例，在看候選結果前公布來源、完整 ID 摘要及停止條件。停止 ID 計入取樣數，不顯示、不補長。若第 n 個停止，forward 次數為 `8+n−1`，已處理位置為 `4096+n−1`。M6 用停止注入測 n=1、17、128，應有 8、24、135 次，另測第 128 個非停止 ID 由上限終止。

### N02 自然輸入與滿長驗收

`input_kind=fixed_ids` 只表示交付方式。另記 `input_origin=synthetic / natural` 和 `execution=forced / greedy / stop_injection`，兩個欄位不能由引擎名稱推論。M6、L6、V4 在第一次跑候選前封存測例名單與輸入摘要，核對 [KV 編碼的品質對照](08-verification.md#n07-kv-編碼的品質對照)。所有失敗與早停照實列出。

| 測例 | 來源與動作 | 能證明的條件 |
| --- | --- | --- |
| `p2-replay-v1` | 合成提示，強制續段 | 固定工作量 `replay_complete` |
| `p2-greedy-v1` | 同一合成提示，同版正式權重 自由取樣 | 解碼與停止診斷，可計 `greedy_128_any` |
| [`p2-text-v1`](02-gguf.md#可重放的文字輸入)與預先列明的自然組 | 驗過來源和分詞，4,096 個提示 ID，同版正式權重 自由取樣 | 滿 128 次才計 `greedy_128_natural`，同時計入 any |
| 停止注入 | 人工控制停止位置 | 只驗 `stop_correct` |

**判定。** 只計正常完成、無強制或注入的貪婪請求。第 128 次取到 EOS 也算滿長。`generated_128` 沿用為 `greedy_128_natural` 的別名。下表假設其餘條件都成立，兩組都有有效結果。

| 合成滿長 | 自然組至少一例滿長 | any | natural | P2 滿長條件 |
| --- | --- | --- | --- | --- |
| 否 | 否 | 否 | 否 | 未達 |
| 是 | 否 | 是 | 否 | 未達 |
| 否 | 是 | 是 | 是 | 通過 |
| 是 | 是 | 是 | 是 | 通過 |

P2 同時要求 `stop_correct, replay_complete, greedy_128_natural, placement_verified, numeric_verified, budget_verified` 全部成立。自然案例在第 17 次合法停止可以通過停止測試，不能由合成組補足長度。未能重建必要輸入、漏跑或缺證據標記 `EVIDENCE/INCOMPLETE`，已知失敗保留首因。不得事後換提示、略過 EOS 或把重放併入速度樣本。證據彙整遵守 [X01 雙卡基準與高精度對照](08-verification.md#x01-雙卡基準與高精度對照)。

### N05 重放與取樣的提交規則

一張票的 `RowSpec` 為每個要求列指定動作。單步路徑每票至多一個改變尾端的動作，只能在最後有效位置。前七塊最後一列只觀察，末塊最後一列和後續單列依測例採強制或自由生成。未要求的列不產生動作。草稿驗證另依 [草稿驗證與狀態對齊](05-context.md#n12-草稿驗證與狀態對齊)。

| 動作 | 提交前驗證 | 鎖內提交的額外效果 |
| --- | --- | --- |
| `observe` | 檢查列、原始 logits、合法遮罩與觀察值 | 只有本票輸入和模型狀態前進，不取樣、不設尾端 |
| `force` | 同上，另驗 `replay_cursor`、續段摘要、下一個固定 ID 與配額 | 記錄觀察到的 argmax。增加 `forced_count` 和游標，設 `replay_tail`，不改自然停止狀態 |
| `greedy` | 驗證真實貪婪結果，預留交付空間 | 遞增 `sampled` 與 `output_seq`，更新 `pending_token`、停止狀態及交付帳 |

`force` 只用於事前固定的診斷。觀察到 EOS 仍比對實際結果並繼續強制路徑。未遮罩非有限值、無合法候選、固定 ID 非法或必要數值比對失敗皆不得提交。兩種尾端互斥，下一張票須先消費原尾端。中止保留舊游標與尾端，重試不重計。重放不建立自然取樣、文字、首字時間或可共享的對話快照。

M6、C4、W4、V3 在第 1、17、64、128 個結果位置分別讓觀察值為 248046，與相同注入位置的生成路徑對照。重放都應有 135 次 forward、135 列觀察、128 個強制結果、127 次送回，首個強制 ID 為 4,138，末個 6,297 留在 `replay_tail`，`committed=4223`、`sampled=output_seq=0`。生成路徑分別為 8、24、71、135 次 forward。

### X03 強制續段的入場配額

解析時把 execution、原始完整提示長度 I、續段總數 F 和預留位置寫入不可變測例。forced 要求 `max_output_tokens=0`、F 等於已驗續段 ID 數，拒絕生成、草稿或前綴共享的混合要求。greedy 和 stop_injection 要求 F=0。矛盾報 OPTION_CONFLICT。固定工作量以 checked 加法驗 `I+F ≤ T`，即使最後一個 ID 不送回也保留位置。超限在 Binding 拒絕，報 I、F 及 T。F=0 僅做 observe，無提示則沿用空輸入規則。

- 提示未完成時游標為 0。完成提示後，每次 force 成功令游標 k 加一，`forced_count=k`，尾端為續段第 k−1 項，`committed=I+k−1`。消費尾端與設定下一尾端在同一提交完成。k=F 即完成，不再核發 force。
- 中斷恢復驗提示、續段摘要及 k。尚有尾端時剩餘預留為 `1+F−k`，核對 committed 加剩餘預留仍為 I+F。只在原診斷範圍內重試，失敗不重複計費或推進。4,096+128 在 T=4,223 即拒絕，4,224 可入場，終點保留 6,297。

**M6、C4、C6、W4**　掃 F=0…128。T 恰足時通過，少一個位置時在建立票前拒絕。已提交 4,223、尚有一個重放尾端時重試，不得再增加 `forced_count`。

### 一次完整的貪婪生成請求

1. 先驗兩片與 Rust 分詞及 CUDA 能力，核對 GPU A 負責 `[0,20)`、GPU B 負責 `[20,40)`。以實際分詞後 4,096 個輸入與 128 個輸出保留 4,224 個位置。模板及特殊 token 已含在輸入中。
2. 依序送八個 512 token 區塊。每塊先跑 A，再把殘差經選定路徑交給 B。單序列第一版一次只提交一塊。兩卡完成同一區間才更新對外可見位置。
3. 最後一個輸入位置的 logits 產生第一個輸出。若剛好輸出 128 個且未提前結束，另有 127 次單 token forward，共 135 次提交。最後已處理 4,223 個位置，另有 1 個輸出尚未送回模型。
4. 結束時可直接釋放。若要保存完整對話，先把最後一個 token 再送入一次且不再取樣，或把它明確記為待處理尾端。報告分列這次額外運算，不能重複輸出。

貪婪取樣選最大有限 logit，同分取較小 ID。檢查未遮罩值的非有限數，合法遮罩與取樣前的原始 logits 分開保存。若所有 ID 都被合法遮罩則報 `NO_VALID_TOKEN`，不取樣、不發布。遇停止 token 即停止，不把停止控制符顯示成文字。分開記錄取樣數、送回模型數與可見輸出量。基準測試若要求恰好 128 步，另做固定 token 重放，不把提早終止的自由生成填長冒充成功。

### 共用案例的計數對照

若每個位置在 40 層各選 8 位路由專家、各算 1 次共享分支，卡段間每列傳四路寬度 2,048 的 FP16 殘差，則應得到以下計數。假設沒有重試、草稿、快取或額外末尾 forward。數值屬於設計期望，並非裝置量測。

| 階段 | 提交次數 | 實際輸入列數 | 路由筆數 | 共享分支列數 | 殘差單程有效 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 8 | 4,096 | 1,310,720 | 163,840 | 67,108,864 |
| Decode | 127 | 127 | 40,640 | 5,080 | 2,080,768 |
| 合計 | 135 | 4,223 | 1,351,360 | 168,920 | 69,189,632 |

上表只適用於每層都運算全部列的 `all_rows` 對照。20+20 時兩卡各有 675,680 筆路由。若殘差經主機中轉，兩段合計 138,379,264 bytes，另計控制資料及取樣。有效列數、實際布局與融合呼叫分欄。

**生成模式。** 要求明確的 `output_row_ids`，逐微批次記錄 logits 要求列、實際最後層 FFN 列、動作列與原始位置的映射。[Strata 的輸出選取](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/program/logits_selection.hpp#L9-L22)限制保存列，b11941 的[末層裁列](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp#L525-L563)在[特定條件](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-graph.h#L1087-L1094)下還會省略部分 FFN 計算。兩者不可用同一計數推斷。KV、循環及卷積狀態仍須更新到所有已處理位置。

若 8 塊 prefill 共 r 列實際進入末層 FFN，其他層不裁列，127 個 decode 各處理一列，則路由數為 `8 × (39 × 4096 + r + 40 × 127)`。每塊只算最後一列時 r=8，總數 1,318,656，A 為 675,680，B 為 642,976。M6、D3 依各層實際有效列及已核准的裁列條件驗算。無法解釋的缺列仍失敗。P2 預設每塊要求末列，核對實際裁列，全列偵錯另跑，分開列帳及比較。

### F03 微批次與裁列映射

`RowSpec` 使用 ticket 內的原始列號。`output_row_ids` 嚴格遞增、無重複且小於 `end−begin`。每個微批次附 `input_map[micro_row] → ticket_row`，每次裁列或重排再附 `source_map[compact_row] → micro_row`。兩表合成後才查 `ticket_row → (RequestKey, sequence_id, epoch, begin + ticket_row)`。多槽的每列先確定所屬 ticket，絕不共用全批的 begin。

1. model 依原始位置組裝 PLE，狀態算子覆蓋整段。末層若允許裁列，殘差、注入、FFN、路由結果用同一份映射。保留每次造訪的實際列、logits 目的列及取樣來源。
2. P2 的八個 prefill 塊各要求 `[511]`，單列 decode 要求 `[0]`。引擎可算更多 FFN 列，額外列仍須列帳。前七塊只觀察。改變 C 的比較用[輸出位置與診斷預算](03-placement.md#n08-輸出位置與診斷預算)另立案例。末塊若拆成兩份 256 列，第一份沒有要求輸出列，第二份緊密列 0 對應微批次列 255、原始列 511、絕對位置 4,095。不得改成每個微批次都要求末列。無法表示空需求時須明列多算成本或拒絕。
3. 提交前核對實際有效列集合、反向索引、共享與路由遮罩、輸出序號及狀態位置。M6、D3、W4、R5 故意把 `511,1023,…,4095` 換成 `0,512,…,3584`，即使路由總數仍為 1,318,656，也要在首個歧異處報 `ROW_MAP_MISMATCH`。另測重複、缺列、跨槽錯配與圖重播沿用舊表。

## 5. 錯誤、取消與觀測

引擎依序經過 `Empty → Inspected → Planned → Loading → Ready → Draining → Closed`。在尚未提交的載入失敗時逆序清理，成功清理才可回 Planned。裝置失效或無法確認排空時進入 Failed，禁止重用該實例。請求依[接收與入槽的原子操作](07-runtime.md#n14-接收與入槽的原子操作)交接。Prefill 與 Decode 都是 Active 內的執行階段。精確命中可直接取樣，任一階段均可取消或失敗。停止生成後在 Draining 清理交付與資源，最後只出現一個 Finished、Cancelled 或 Failed 事件。

引擎的載入回滾、請求終態與 P5 管理狀態分開。關閉順序依 [K19 工作者與裝置資源的卸載](07-runtime.md#k19-工作者與裝置資源的卸載)。單一實例 Closed 後不可再開。管理者可依 [K20 未載入時的管理權與入場](07-runtime.md#k20-未載入時的管理權與入場) 從沒有活動實例的狀態接受全新的載入。

### F11 錯誤處置與缺值

`category` 決定處置範圍，`code` 給出首因，`phase` 指向發生階段。下表的結束碼供 inspect、plan、run、bench 等單次操作使用。`test tiny` 將內層結果記作 `inner_exit`，外層固定依[執行器規則](07-runtime.md#執行器證據與退出碼)彙整。0 表示要求的操作已完成。成功的 inspect 可以含試算，bench 缺必要證據則回 9。服務逐請求回傳相同錯誤物件，不因請求錯誤退出整個程序。

| 類別與結束碼 | 代碼舉例與時點 | 本次操作的處置 |
| --- | --- | --- |
| `INPUT` 2 | `EMPTY_INPUT, CONTEXT_LIMIT, NO_VALID_TOKEN, OPTION_CONFLICT, INVALID_OUTPUT_PATH, INVALID_MODEL_PATH, MODEL_AMBIGUOUS` | 解析或入場即拒絕，既有模型保留。步中遮罩無解只中止該步並結束請求 |
| `MODEL` 3 | `ROOT_NOT_FOUND, MODEL_NOT_FOUND, INVALID_HEADER, INVALID_RANGE, SHARD_MISMATCH, DIGEST_MISMATCH, LIMIT_EXCEEDED, SOURCE_CHANGED` | 關閉未交接租約。限制超標區分於內容不符，不以舊計畫替代 |
| `CAPABILITY` 4 | `DIRECT_IO_UNSUPPORTED, UNSUPPORTED_MODEL, UNSUPPORTED_QUANT_TYPE, UNSUPPORTED_OP, UNSUPPORTED_PRETOKENIZER, UNVERIFIED_CAPABILITY` | 探測缺項、形狀或指定路徑不支援時列出必要證據，不降級 |
| `BUDGET` 5 | `EXPERT_CAPACITY, POOL_LIMIT, QUEUE_FULL, RESOURCE_RACE, OOM` | 列出池和缺額。僅在自動載入期間遭遇後兩碼，且尚未接受請求時，可排空後重規劃一次 |
| `PLACEMENT` 6 | `DEVICE_MISMATCH` | 拒絕與計畫不符的配置與執行位置，失效能力須重測 |
| `STATE` 6 | `ROW_MAP_MISMATCH, STALE_EPOCH, MANAGEMENT_BUSY, DEPENDENCY_CYCLE, RESUME_GAP` | 拒絕錯誤步驟，隔離不可信狀態。缺續跑紀錄時拒絕用舊快照接手。已過期回呼只清自身租約 |
| `IO` 7 | `SHORT_READ, READ_FAILED, WRITE_FAILED, DELIVERY_UNKNOWN` | 附操作、分片、位移、期望和實際長度。必要讀取失敗才中止相依票，來源失效依 N10 處理。排空後回收。交付不明禁止重送 |
| `BACKEND` 8 | `KERNEL_FAILED, DEVICE_LOST, TIMEOUT` | 此類別指本引擎內的硬體或執行失敗。記錄算子或期限，排空相依工作。致命裝置錯誤或排空逾期則隔離實例 |
| `NUMERIC` 8 | `NONFINITE, INVALID_ROUTE` | 附首個層、列與 slot，拒絕發布非有限值或非法路由 |
| `EVIDENCE` 9 | `INCOMPLETE, MISMATCH` | 核對缺件或判準失敗，保存原始證據，不能改記為通過 |
| `CANCELLED` 130 | `USER_CANCELLED` | 停派、撤銷未核發寫入的項目、排空。依原身分回傳同一終態 |

每個 `Error` 帶 `category, code, phase, retryable, detail`，可附裝置、層、位置與底層錯誤。取消與提交透過同一份請求記錄及其鎖決定先後，見[接收與入槽的原子操作](07-runtime.md#n14-接收與入槽的原子操作)。已交付的文字不能撤回。取消取得鎖後不再核發寫入資格，已核發的寫入須完成或標記交付結果未知。等待額度時放開鎖，依[串流寫入與慢讀恢復](07-runtime.md#n15-串流寫入與慢讀恢復)喚醒。

`retryable` 表示呼叫者可在條件改正後建立新請求，不授權內部自動重送。預設 false。只有明確未接收的暫時忙碌、沒有交付且已證明回收的暫時資源競爭可為 true。佇列滿用 `BUDGET/QUEUE_FULL`。同一請求的私有步重放另依[提交後的失敗與交付](05-context.md#f04-提交後的失敗與交付)，與載入重規劃分開計次。保存首因和後續清理錯誤，隔離優先於重試。`delivery_status=delivery_unknown` 可與 Failed 或 Cancelled 並存，不能報 Finished。

數值缺失一律使用 `value=null` 並附 `reason`，如 `not_observed, aggregate_only, not_applicable, no_visible_text`。實測零填 0。`unknown` 只用於能力或分類狀態。M4、B6、W5、R6、R7 各測載入時短讀、第一步短讀、已有輸出後短讀、斷管及載入競爭，核對首因、已發布序號、租約及實際嘗試次數。

事件最少含 `run_id, instance_id, request_id, request_generation, sequence_id, epoch, sequence_version, delivery_revision, step_id, phase, begin, end, start_ns, duration_ns, device_id, status`。入槽前尚無序列或純交付事件沒有步驟時，相應欄位依缺值規則處理。搬運事件另列方向、用途與實際 bytes。不同裝置時鐘不可直接相減，缺少校準時只報主機包圍時間和各卡局部耗時。預設不輸出提示原文、路徑、token 或 logits。診斷重放資料與一般摘要分開。

## 6. 契約驗收

| 編號 | 注入條件 | 預期 |
| --- | --- | --- |
| M1 | 純離線讀取模型目錄與裝置快照 | 不建立 CUDA context，重算計畫一致 |
| M2 | 以外部比例取代 cut、注入引擎選項或在非 CUDA 建置要求雙卡 | 未知選項回 INPUT，缺 CUDA 回 CAPABILITY，均不啟動推論 |
| M3 | 預計切點 20、實際 21，或 GPU 指定層實際用 CPU | 拒絕進入 Ready，報期望與實際 |
| M4 | 在第二張卡載入、最後一塊 prefill、首次 decode 分別注入失敗 | 不洩漏映射與事件，不交付失敗步的輸出 |
| M5 | 排隊到綁槽交接、派送中、提交前後各取消兩次 | 單一終態、無重複提交、慢讀恢復依序寫入、槽位不接受舊事件 |
| M6 | P2 共用案例完整生成，另測第一步即停止 | 逐列對帳。核對 8+127、8+0、8+16 次 forward 和精確命中的零次 forward 取樣，分別核對觀察、強制、自然滿長及草稿另組的輸出位置 |
