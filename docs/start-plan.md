# LayerFerry 開工計畫

## v0.2.8-dev.48.4

[完整組與封存輸入邊界](cuda-lab.md#v028-dev484) 補足證據分類與輸出路徑審查。完成同建置回歸與重審後，再從下一節的 T02 生命週期驗證繼續；不由工作站子集解鎖 T03。

## v0.2.8-dev.48.3

[Z07 與 T09](cuda-lab.md#v028-dev483) 先證明「有完整證據的數值差異」與「不能重驗的證據」不是同一種結果，並保留依賴受阻及跨批觀察。這是進入下列 T02 三次生命週期診斷前的工作站工具門檻，不核發正式 T02 或 T03。

## v0.2.8-dev.48.2

先完成[工作站證據聯驗](tiny-cpu.md#v028-dev482) 的回歸、同版重驗與獨立審查。下一個 T02 診斷依 [Z11](design/07-runtime.md#z11-整批證據與續跑) 實作冷啟、同程序清序列後暖跑、完全重啟；區分模型權重沿用與序列狀態清空，不能靠相同最終 token 宣告清理完成。本工作站子集不放行正式 T02 或 T03。

## v0.2.8-dev.48

[原生相容實驗](tiny-cpu.md#v028-dev48) 把同一分數的 top-k 組集合重放，和完整模型的 FP32 運算／序列狀態分開驗證。單一視窗吻合不得代替原生兩種切法互驗，也不得放行正式 T03。`cpu-window-msvc-v1` 僅為固定 Windows 工作站的 Tiny 診斷，並非新預設、跨平台契約或 GPU 演算法。

## v0.2.8-dev.45

[工作站 v27–v29](cuda-lab.md#v028-dev45) 補齊目前清單的必要格與重跑鏈判讀。依賴失敗與實際觀察值分列，另跑的診斷不得取得相依資格。T09 尚非 Y14 全工作站結案：仍需原生長例差異判定、同檔正式 T00–T02 放行條件、每卡正式 T03 與後續聯測。重跑限定整批重新執行，未實作局部續跑，禁止跨建置借用舊結果。

## v0.2.8-dev.42

[工作站 v24–26](cuda-lab.md#v028-dev42) 已實作 Y06 載入後專家及 PLE 故障、Z06 寫入程序中斷與新目錄重跑、Z07 真實上游壓縮尾鍵匯入及受控取消。原生 2052 須獨立記 FAIL。下一步優先按第 07/08 章建立工作站必要格、依賴受阻與 T09 證據稽核；不可把局部重跑或穩定模式視為整批正式資格。

## v0.2.8-dev.39

[工作站 v21–v23](cuda-lab.md#v028-dev39) 接入私有副本錯檔拒絕、Y06 視圖比較器負控、四短一長與全列投影。四短是 one、ple、replay、greedy，非同一提示的四種切法。長例 force 與自由生成不可互換。下一批優先補 Y06 通過載入後的運算故障、Z06 真實寫入中斷及 Z07 原生尾鍵匯入／取消；保留原生相容性失敗與 T09 受阻狀態。

## v0.2.8-dev.36

[工作站 v18–v20](cuda-lab.md#v028-dev36) 已接 Z05 CPU 雙端、Z06 預算邊界及 Z07 受控尾鍵。Z06 仍須整合真實逐票留存的故障回執，Z07 仍須外部原生快取匯出、相容性拒絕與提交前取消。下一批優先補工作站同檔錯檔與 Y06 映射注入、四短一長及全列診斷；逐項對照第 08 章，不由子集核發 T02。

## v0.2.8-dev.33

[工作站 v15–v17](cuda-lab.md#v028-dev33) 接入 LM Head、雙停止 ID 與回滾；重跑九組 CPU 檢查並以同檔一般 CLI 核四種切段。以下依 [08 章](design/08-verification.md) 分清已取證與待補項，未把獨立 lib-test 或舊 CPU 套件當本版結果。

- T00/T01：已有正常來源雙跑、Y06、P1、Y12 及 Y03 兩組資格路徑。仍須補齊同檔錯檔及映射故障矩陣。原生長例 Y03 上游失敗時，Rust 相依長例維持 BLOCKED。
- T02：已接 Y07 各主要站、停止注入與部分故障。四種切段是同一短提示，不替代四短一長或全列診斷。核對所有 Y06/Y07 故障首次分歧、Y03 分段範圍及 Y11 區塊負例；FP32、Q8 原生失敗仍獨立列出。
- 下一批依序把 Z05 雙端專家派送模擬、Z06 容量限額、Z07 尾端鍵邊界接到同檔驗收。這不是雙卡協同。T03 仍須前置通過，不能以逐卡八步取代。

**dev.28–30** [工作站 v12–v14](cuda-lab.md#v028-dev30) 接入 QSA、MoE 與 RAM PLE 的 CPU 實驗。下一站為 LM Head 全詞表、雙停止與錯列，另補 Y06 剩餘項與正式 CPU 資格缺口。原生組與穩定組不得互補。

**dev.25–27** [工作站 v9–v11](cuda-lab.md#v028-dev27) 已加入 HC、RoPE 及 GDN 的固定 CPU 測例。下一批按 Y07 補同檔 QSA、Router／Expert／Shared 與 PLE；LM Head 及其他未完項目仍須另驗。

**dev.22–24** [工作站 v8 子集](cuda-lab.md#v028-dev24)：完成狀態與固定整圖檢查、Y06 CPU 轉換前視圖及 Y07 Embedding／RMSNorm。待補同檔 HC、RoPE、GDN、QSA、MoE、PLE、LM Head；Y06 的實際配置存活區間、算子後轉換與 GPU 布局仍另驗。

**dev.19–dev.21**：已完成[規格、註冊與分段執行邊界](multi-model-plan.md#dev19dev21-實作與驗證)。下一批從 dev.22 狀態與 CUDA 布局檢查開始；之後回到同檔 Y06/Y07。正式工作站驗收順序不變。首輪仍只實作 Qwen4。

**v0.2.8-dev.18** [工作站 v6 子集](cuda-lab.md#v028-dev18) 已串接 Y11 長例，原生五個失敗保留。後續補同檔 Y06/Y07 逐站與故障驗收，不能以 lib-test 或另支 GPU 實驗補票。

**v0.2.8-dev.17** [工作站 v5 子集](cuda-lab.md#v028-dev17) 加入 Y11 混合精度短例，下一步同檔 Y11 長例區分固定續段和自由生成，分別對照原生與穩定參考。

**v0.2.8-dev.16** [工作站 v4 子集](cuda-lab.md#v028-dev16) 完成 Y03 短例雙組及長例回歸；下一步整合 Y11 Tiny 量化與混合精度對照，仍需區分上游原生相容性和穩定模式。

**v0.2.8-dev.15** [工作站 v3 子集](cuda-lab.md#v028-dev15) 已用同檔 CPU 路徑驗 Y03 穩定長例，原生長例資格失敗，禁止作為候選基準。下一步補短例 1、4、8、32 分段和 Y11；未核發正式 T03。

**v0.2.8-dev.14** [工作站 v2 子集](cuda-lab.md#v028-dev14) 完成 Y12 雙環境重建、Y03 長例參考資格；下一步在同一工作站執行檔提供受限 Rust 狀態觀察，僅允許已合格的選列組，另補短例與 Y11。不拼接舊版 lib-test 成績。

**v0.2.8-dev.13** [workstation schema 3](cuda-lab.md#v028-dev13) 完成固定前置子集的 M4 身分及重驗。下列完整驗收項仍未全部滿足；下一步擴充 Y12 離線重建與 Y03 雙參考資格，換規格重發 suite_id。

**v0.2.8-dev.12** [工作站執行檔](cuda-lab.md#v028-dev12) 已實作 CPU 優先分派及受限 GPU 診斷；schema 1 雙跑不是正式工作站清單。下一步建立工作站規格與建置、環境身分綁定；不得將舊收據改標為正式前置。

**v0.2.8-dev.11** [GPU 顯存預算](cuda-lab.md#v028-dev11) 改採雙讀數低值。以下為正式工作站前置清單，不是放行收據。

### 工作站同執行檔前置

- [ ] 凍結同一 CUDA 工作站執行檔、工具鏈、模型識別、裝置 UUID 及環境契約，按第 07 章 M4 建新 `suite_id`。目前 `cuda_lab` 是獨立例程，進入 `run` 即呼叫 `devices()`；不得拿來充當無 GPU 前置路徑。正式入口須先分派 CPU 前置，前三關不建 context。
- [ ] T00：重新取得兩份固定三檔驗檔證據；核對錯檔拒絕、來源與 Y06 映射，依 K02 重驗封存、撤銷與重跑身分。
- [ ] T01：CPU 獨立程序重建 Y12、P1 52 列與六負例、Y03 雙參考及六個長前綴；上游失格停止相依驗收。
- [ ] T02：核 Y06 執行視圖、Y07 各站故障、Z05–Z07、四短一長、全列及停止控制、Y03 分塊、Y11 混合。保留原生和穩定兩條結果，不拿 CPU 既有批次補票。
- [ ] T03：前置合格才驗 sm_75、cuBLAS、非方矩陣、Y07、派送與非同步完成失敗、清理及完整批次；T09 隨原清單彙整。參見 [執行契約](design/07-runtime.md)、[驗收矩陣](design/08-verification.md)。

**v0.2.8-dev.10** [重載壓力](cuda-lab.md#v028-dev10) 完成有限輪次；下一步同步比對 UUID、SMI 和 Driver API 的顯存讀數，建立正式工作站同執行檔 T00–T02 清單。現有 CPU CLI 和隔離 GPU 例程不可拼成正式 T03。

**v0.2.8-dev.9** [同程序多請求](cuda-lab.md#v028-dev9) 已驗狀態重設與短請求重用；下一步驗多次載入／卸載與長短混合壓力、核對正式單卡前置缺口。

**v0.2.8-dev.8** [受控生成停止](cuda-lab.md#v028-dev8) 已逐卡驗證；不是自然生成 EOS。下一步驗同程序多請求狀態隔離與顯存回收。

**v0.2.8-dev.7** [分段預填](cuda-lab.md#v028-dev7) 已驗 1、127、512 列提交。尚待生成停止、多請求回收及正式單卡入場。

**v0.2.8-dev.6** [同卡長例重試](cuda-lab.md#v028-dev6) 兩對通過。待補分段提交一致性、生成停止與多請求顯存回收。

**v0.2.8-dev.5** [GPU 4096+128](cuda-lab.md#v028-dev5) 已跑固定矩陣。下一步補同卡長例正常／重試配對、不同切段、停止與連續多請求回收，再談速度與正式 T03。

**v0.2.8-dev.4** [單卡八步生成](cuda-lab.md#v028-dev4) 完成固定短例。下一步擴大驗證不同前綴、分隔符與停止邊界；不將八步結果外推為長上下文或正式 T03。

**v0.2.8-dev.3** [隔離式整圖實驗](cuda-lab.md#v028-dev3) 另獲核准，覆蓋下方歷史待核准狀態。已完成固定單步，未放行多步、正式建置、雙卡或發布。

**v0.2.8-dev.2.1** [顯存交接](cuda-lab.md#v028-dev21) 已驗兩卡各八個中斷點。整圖仍未放行。

**v0.2.8-dev.2** [共用工作區](cuda-lab.md#v028-dev2) 已完成獨立配置與回滾實驗；dev.3 需另行核准獨立八層試驗，T03、正式 CLI 與發布仍不放行。

**v0.2.8-dev.1** [邊界算子](cuda-lab.md#v028-dev1) 已補齊，整圖尚未放行。下一步須釐清獨立整圖驗證範圍，另驗層間裝置緩衝、序列回滾及停止條件。

**v0.2.7** [MoE 路由與專家](cuda-lab.md#v027) 已逐卡驗證。v0.2.8 先盤點整圖缺口和實驗權限，不能用單站通過取代正式 T03。

**v0.2.6** [QSA 與 KV 快取](cuda-lab.md#v026) 已通過逐卡穩定選列對照；下一步 v0.2.7 MoE 路由和專家運算。尚未整圖串接或放行 T03。

**v0.2.5** [GDN 單站](cuda-lab.md#v025) 已驗六層權重、逐卡切段和狀態。v0.2.6 再驗 QSA 選列和 KV 快取，不代表正式 T03 已過。

**v0.2.4** [逐卡實驗](cuda-lab.md#v024) 已核對三個基礎算子；下一步 v0.2.5 GDN 單站與狀態對照。不得以單站實驗取代 T03 前置。

2026-12-23 · **v0.2.3** [裝置實驗](cuda-lab.md)已按偵測、配置、傳輸和 SGEMM 順序完成。下列階段表的正式前置條件不變，尚不可將實驗接入模型。

2026-12-23 · **v0.1.34 已跑通 Windows x64 的 Tiny Qwen4 CPU 推論，正驗證各算子與序列狀態。** Rust 提供三檔驗證與固定 ID 貪婪生成，兩條命令各自回報結果。先看[怎麼執行、驗證結果和現有限制](tiny-cpu.md)。CUDA 和正式 GGUF 仍在後續階段。

[架構總覽](architecture.md) · [八章與驗收索引](architecture.md#詳細設計與驗收索引) · [十二項複查](architecture.md#開工前十二項核對) · [固定三檔](design/02-gguf.md#tiny-qwen4-來源與張量驗證) · [398 筆來源清單](tiny-qwen4-tensors.csv)

## 開工前確認表

**目前進度。** 下表保留 T00 原定關卡。已實測來源驗證、權重毀損、路徑隔離、外部雙跑與部分異常。推論另沿 T01、T02 建立可用的 CPU 路徑，沒有核發整個階段的完成資格。完整條件見[二十項核對](architecture.md#模型庫與開工前二十項核對)。

| 首批要確認的事 | 決策 | 交付時要看到的反例 |
| --- | --- | --- |
| [K01 開發版與可攜版的根判定](design/02-gguf.md#k01-開發版與可攜版的根判定) | 開發完整後綴優先，可攜版用固定標記。模型根與禁止寫入的範圍分開判定 | 專案和 release 各有一個模型根，從第三處啟動，只讀選定位置 |
| [K02 驗檔結案與證據發布](design/07-runtime.md#k02-驗檔結案與證據發布) | 先暫存，等來源排空後再封存單次及整批 | 在最後讀取、關檔和兩次發布之間中斷，讀者不能看見假成功 |
| [K03 未建立輸出時的錯誤](design/01-modules.md#k03-未建立輸出時的錯誤) | 無安全輸出時只回標準錯誤。參數錯誤和發布故障分開 | 清單與輸出同時錯誤，先報清單、零模型讀取、零輸出檔 |
| [K04 驗檔期限與取消](design/07-runtime.md#k04-驗檔期限與取消) | 驗檔上限 120 秒，另有 5 秒結案期限。實機驗收含啟動寬限，外部上限 130 秒 | 到期前、正好到期、到期後與取消競爭都有固定判定 |
| [K05 驗檔和搬移的分別放行](design/08-verification.md#k05-驗檔和搬移的分別放行) | 空庫驗拒絕，一份真檔驗兩次，另一個實體位置單獨驗搬移 | 同一份檔案換兩個路徑寫法不能宣告搬移通過 |

**這一版的交付範圍**

| 項目 | 已驗證 | 仍需補齊 |
| --- | --- | --- |
| T00 驗檔 | 三檔、398 筆帳、模型識別、[三種選路各雙跑及退出碼核對](tiny-cpu.md#v0117-t00-監看與-cpu-缺口)、損毀及檔案保護測試、[K02 寫入中斷與撤銷](tiny-cpu.md#v0118-k02-中斷與撤銷)、[K04 外部逾時與鎖回收](tiny-cpu.md#v0119-k04-外部逾時)、[K04 內部取消與重試](tiny-cpu.md#v0120-k04-內部取消)、[S08-10 CPU 可攜版](tiny-cpu.md#v0121-windows-cpu-可攜版)、[S08-01 同碟兩份實檔](tiny-cpu.md#v0122-s08-01-雙來源切換) | 其餘 K01–K05 故障時序；異碟另依 K17 |
| T01 對照 | 兩個隔離環境重建完整前綴 A、分塊快取 B，保留上游原生與穩定選擇兩組結果；Y03 已核短例及長例穩定組，另驗[同分邊界與快取](tiny-cpu.md#v0112-qsa-同分選列)、[合成 52 列與六個負例](tiny-cpu.md#v0123-p1-合成參考)、[Y12 離線材料與雙環境短例](tiny-cpu.md#v0124-y12-離線重建)、[雙環境長例](tiny-cpu.md#v0125-y12-長序列重建)、[schema 2 預檢與外部短例驅動](tiny-cpu.md#v0126-k06-短例驅動)、[雙模式自動驗收與批次續跑](tiny-cpu.md#v0130-cpu-基準與續跑)、[Rust 收尾協調與封存 v2](tiny-cpu.md#v0133-cpu-收尾) | 未修改原生長例仍未合格、系統層隔離、完整 schema 2 原生排程 |
| T02 候選 | FP32 4,096＋128、強制重放、短序列停止注入、[Y11 碼字與混合短例](tiny-cpu.md#v014-y11-混合精度測試)、[混合長例](tiny-cpu.md#v015-y11-長序列與路由)、K07/X04 編碼測例、[Z05 雙端 CPU 模擬](tiny-cpu.md#v016-z05-cpu-雙端派送)、[Z06 固定重放全歷史核對與留存預算](tiny-cpu.md#v017-z06-串流核對與留存)、[Y03 固定重放的原票觀察、另切分段與回滾](tiny-cpu.md#v018-y03-分段與冷重算)、[Y07 RoPE 與 QSA 單站、串接及遮罩](tiny-cpu.md#v019-y07-rope-與-qsa)、[Y07 GDN 六層單站、整段及分段](tiny-cpu.md#v0110-y07-gdn)、[Y07 嵌入查表與 34 站 RMSNorm](tiny-cpu.md#v0111-y07-embedding-與-rmsnorm)、[Y07 HC 四路混合與注入](tiny-cpu.md#v0113-y07-hc)、[Y07 MoE 路由與專家](tiny-cpu.md#v0114-y07-moe)、[Y07 RAM PLE 逐站與分段](tiny-cpu.md#v0115-y07-ple)、[Y07 LM Head 全詞彙與雙停止 ID](tiny-cpu.md#v0116-y07-lm-head) | 原生選列差異、Y07 放行矩陣與故障覆蓋複核、其餘序列狀態驗收、正式測試清單與 T09 報告 |
| T03 以後 | 保留設計及既有離線資料 | 單卡、雙卡、CPU 分流、磁碟查表、KV 外移及正式 GGUF |

目前先停在這裡。後續按下方關卡補齊 CPU 證據，再開始 GPU 實作。

## 技術與範圍

- **一個 Rust 專案。** 單一 `layerferry` Cargo 套件，Edition 2024，`x86_64-pc-windows-msvc`。同名函式庫和 CLI 共用模型描述、預算、Qwen4 計算圖、CPU 算子、調度與狀態。`cuda` 功能預計在 T03 加入。詳見[目錄和所有權](design/01-modules.md#1-目錄與依賴方向)。
- **一條 CUDA 路徑。** [CPU 實驗基準](tiny-cpu.md#v0134-cpu-實驗基準)只允許選配建置依序驗裝置、配置、傳輸和矩陣；正式 T03 必須另驗前置、CUDA Driver API、cuBLAS 和以 nvcc 預編譯的專用核心。Rust 經 cudarc 管理呼叫，CUDA 只接收已驗證的工作與緩衝。首輪只針對 RTX 2080 Ti 的 `sm_75`。禁止在 GPU 測試失敗時改跑 CPU 並沿用原結果。
- **兩種來源。** `tiny-qwen4-v1` 直接讀固定兩個 JSON 和一個 Safetensors。正式 Qwen4-35B-A3B 沿用雙片 GGUF，本機 `qwen4-35b-a3b-ud-q8` 為第一組，再按[量化開工順序](#各量化版本的開工順序)擴充指定的八組。n-gram 表留在第二片。沒有格式轉檔、外部引擎接入或其他模型架構的開發工作。獨立 Python 參考只用於測試。

## 開發順序

| 交付 | 最小可驗證結果 | 何時停下 |
| --- | --- | --- |
| 1．T00 Rust 驗檔 | [84 bytes 小檔](design/02-gguf.md#t00-小檔與拒絕測例)可先測解析。固定三檔驗出 398 筆、334 筆啟用及唯一的 model_id，錯檔有明確首因 | 缺工具先處理建置。缺權重可完成小檔測試，T00 保持受阻 |
| 2．T01 參考 | 先重建合成 52 列與六個負例。隔離的 Python CPU 參考從 `[42]` 開始，完成五組 Tiny 案例及有狀態對照 | 缺相依套件、權重映射不明或兩次重建不符，停止發布參考包 |
| 3．T02 候選 | Rust 純量 CPU 依序驗算子、FP32 全圖與專家 down 的 Q8_0 混合組 | 任一首差先縮成固定輸入和單一算子。不能拿候選替自己建立答案 |
| 4．T03–T04 | 用 CUDA 建置重驗前置，再單卡全層、雙卡 4+4，驗反向卡序與主機中轉 | 缺能力或峰值無法控制，保留已驗範圍 |
| 5．T05–T09 | 從 T04 分別測 CPU 專家、磁碟 n-gram 表、KV 外移，再驗 12 種組合，T08 草稿選配 | [Y14](design/08-verification.md#y14-必要驗收矩陣) 工作站必要項未齊，不能進入正式整模雙卡驗收 |
| 6．正式 Q8 | Rust 解析原始兩片、詞表及分詞，另驗 CUDA 算子。獨立站、單層、連續四層通過後，才做 P2 的 20+20 整模實測 | 正式 P0、[Z12](design/08-verification.md#z12-正式-q8-從算子到四層) 或 Tiny 工作站任一受阻均停在 P2 之前 |
| 7．多種量化 | 在同一套 Qwen4 圖加入逐張量解碼、逐投影預算與三種磁碟列格式，依下表逐批驗收 | 每版獨立驗證。缺原檔、未驗核心或峰值無上界時，列出最後通過的層級，保留已驗過的版本 |

前五批依[測試節點](design/01-modules.md#z10-可獨立執行的測試節點)排程。正式 P0 的來源、詞表探測與 Q8-A 可獨立提早做。第 6 批的 Q8-B、C、D 需 Q8-A 及 Y11 Tiny，Q8-E 再等三個單層與 T04。第 7 批的離線格式測例可先準備，整模沿用已驗的第 6 批流程。首輪以文字和命令列為限。圖形介面、服務、視覺輸入、速度比較和 1M 長文均在本輪範圍外。

## 建立目錄與模型庫的順序

**此表列出各批完整目標。** 已經建立的路徑見[現有分工](tiny-cpu.md#已實作的資料流)。 先看[總覽與目錄](architecture.md#專案目錄與模型管理)。每批只建立有呼叫端、測例及完成條件的檔案。新 Rust 模組依 S01 在所屬目錄的 `mod.rs` 登記。首輪維持一個套件，使用者權重與測試紀錄不隨 Git 或發布包分送。

| 時點 | 新增或擴充的路徑 | 交付與停點 |
| --- | --- | --- |
| T00 放檔前 | [S01 專案目錄與模組邊界](design/01-modules.md#s01-專案目錄與模組邊界) 的根設定、`.gitignore` 及 `models/` 約定 | 檢查索引及排除規則，再由使用者提供 `models/Tiny-Qwen4/` 三檔或外部位置。空庫可跑離線反例。依 K05 驗 S08-01 選路、02 與 10 的 CPU 部分 |
| T00 驗檔 | `src/cli/`、`src/contract/`、[S02 模型目錄與版本選取](design/02-gguf.md#s02-模型目錄與版本選取) 的 Tiny 部分、[S06 權重路徑與共用分片](design/06-model-placement.md#s06-權重路徑與共用分片) 的唯讀與輸出部分 | 只解析一個 Tiny 來源，按下表驗 T00，無正式目錄遍歷、GGUF、Python 或 GPU 依賴 |
| T01 參考 | [S08 測試目錄與多模型驗收](design/08-verification.md#s08-測試目錄與多模型驗收) 的 `tests/reference/` 及 `src/cli/test.rs` | 依 [K06](design/08-verification.md#k06-測試驅動與注入權限) 將同組已選定來源交給隔離參考，核對摘要和數值。來源與答案分開保存，不能把執行環境裝進模型目錄 |
| T02 CPU | [S03 單一模型的規劃與預算](design/03-placement.md#s03-單一模型的規劃與預算)、[S04 計算圖與專家程式分工](design/04-experts.md#s04-計算圖與專家程式分工)、[S05 模型切換與序列所有權](design/05-context.md#s05-模型切換與序列所有權) 的純 CPU 部分及 `src/runtime/` | 依序驗算子、狀態、計畫、排程、可回收實例與 Y11。依 [K07](design/03-placement.md#k07-混合派送的核心識別)、[K08](design/04-experts.md#k08-混合量化的來源與布局) 驗布局與核心，依 [K17](design/07-runtime.md#k17-換位置後的續跑判定) 測續跑判定。先用合成工作驗 S08-08，不能標為已驗真實換版 |
| T03–T04 | [S07 建置與模型生命週期](design/07-runtime.md#s07-建置與模型生命週期) 的 `build.rs`、`cuda/`、`src/cuda/` 及 `tests/workstation.rs` | 先重查 CPU 依賴，後驗 CUDA 新建置的前置、單卡、雙卡、規劃與執行事件。依 [K19](design/07-runtime.md#k19-工作者與裝置資源的卸載) 驗裝置工作者最後退出 |
| T05 專家 | `src/cpu/pool.rs`、`src/planner/owners.rs`、`src/experts/queues.rs`、`tests/device/experts.rs` | 從 T04 分別驗 75% 和 50% 專家留在 GPU，依 K06、K07 分列固定路由及自然參與，兩種比例獨立報告 |
| T06 磁碟 | `src/planner/lookup.rs`、`src/storage/workspace.rs`、儲存模組的對齊、非同步讀取、快取與排空、`tests/device/ple.rs` | 從 T04 依 [K09](design/06-model-placement.md#k09-磁碟測試的工作目錄)、[K10](design/06-model-placement.md#k10-私有探測與冷快取) 驗原表、一般讀、直接讀、取消與快取衝突。無須等待 T05 |
| T07 狀態與聯測 | `src/context/residency.rs`、`src/context/checkpoint.rs`、`tests/device/kv.rs` 和 `tests/device/integration.rs` | T07-KV 從 T04 獨立開始。與 T06 通過的單項驗 T07-Disk-KV，再彙整為 T07-Complete。Y10 十二格按各自前置另驗，換磁碟依 K17 追到相依格 |
| T08 選配 | `src/qwen4/draft.rs`、`src/context/speculative.rs`、`tests/device/draft.rs` | 只在 T07-Complete 與草稿圖確認後啟用。故障保留，不能改寫無草稿基準 |
| T09 彙整 | `src/cli/test.rs`、`src/telemetry/summary.rs` 及 `tests/cases/proof.rs` | CPU 範圍自 T02 起就需要報告。工作站另核對 T07-Complete、十二格和收尾。依 Z11 附完整批次與受阻項 |
| 正式 P0 | `src/model/catalog/`、`src/model/gguf/`、詞表、`src/cli/config.rs` 和 `src/cli/commands.rs`、`src/storage/directory.rs`、`src/planner/report.rs` | 先用合成樹驗 S08-03 至 07，再依 [K11](design/02-gguf.md#k11-正式雙片的離線驗證)、[K12](design/03-placement.md#k12-離線快照與規劃交接) 分驗本機 Q8 與離線試算，按 [K13](design/02-gguf.md#k13-共用表的有界列舉)、[K14](design/02-gguf.md#k14-選取生效與來源變動)、[K15](design/03-placement.md#k15-庫內檔長與共用資格) 驗共用表、選取和盤點。可提前做來源和 Q8-A，沒有實作的執行命令不對外宣告 |
| 正式 P2 與 7a–7e | P2 加入 `tests/device/switch.rs`。各版在 `models/Qwen4-35B-A3B/` 有自己的目錄。擴充 `src/model/profiles.rs`、`src/model/quant/`、`src/cpu/quant/`、`cuda/quant/` 及核對表 | 每版獨立驗同版重載。兩版放行後依 [K18](design/05-context.md#k18-跨版配對與隔離證據) 驗一般跨版，指定配對分批補齊。每版的放行條件見[量化批次](#各量化版本的開工順序) |
| P3 混合 | `src/experts/replay.rs`、`tests/device/experts.rs` | 先比固定派送，再比實際命中，核對每版主機與雙卡的分工 |
| P4 長文 | 擴充 `src/context/checkpoint.rs`，新增 `src/context/prefix.rs`、`tests/device/long.rs` | 分級驗 KV 外移、編碼品質、完整恢復及重載後的隔離 |
| P5 選配服務 | `src/runtime/service.rs`、`src/runtime/switch.rs`、`src/context/resume.rs`，擴充 P2 已有的 `tests/device/switch.rs` | 單槽先依 [K20](design/07-runtime.md#k20-未載入時的管理權與入場) 和 K19 驗 S08-09 的重複操作、失敗隔離、排空與回執，才開多槽。首輪 CLI 不依賴服務 |

**資料分區。** 開發端只追蹤根設定、程式、公開測例和文件。權重使用預設的 `models/` 或外部模型根。`target/cpu/` 和 `target/gpu/` 可各自重建。範例在專案外的 `D:/lf-tests/` 放測試清單和分次隔離的輸出目錄，`D:/lf-ref/` 放參考環境。T06 另以 `D:/lf-work/` 存放有界暫存，與模型、參考、來源清單和證據目錄分開。重建程式不改動模型和舊證據。

## 第一批怎麼做

### 建置與依賴

1. 確認 [Windows MSVC 目標](https://doc.rust-lang.org/rustc/platform-support/windows-msvc.html)、VS 2022 x64 工具、連結器、Windows SDK 與能編譯 Edition 2024 的 Rust stable。記錄 `rustup show active-toolchain`、`rustc -Vv`、`cargo -V`、MSVC 與 SDK 的實際版本。檢查 `cl.exe` 和 `link.exe` 的完整路徑，兩者須來自選定的 MSVC 工具集。第一次建置前固定確切 Rust 修訂版及目標到 `rust-toolchain.toml`，不使用浮動版本當驗收依據。
2. T00 的 `Cargo.toml` 宣告套件、函式庫和 CLI，`default = []`。以 `serde`、`serde_json` 的 [MapAccess](https://serde.rs/deserialize-map.html) 逐物件檢查解碼後的重複鍵，在轉入結構之前檢查深度、型別及欄位數。`sha2` 串流驗 SHA-256，`windows-sys` 只為所需檔案身分與保護操作開功能。CSV 按第 02 章固定欄位與正規化讀取。這一批不引入 CUDA 套件、Python 執行期或推論框架。
3. 首次準備依賴時由維護者產生一次 `Cargo.lock`，審查套件來源、授權、功能、校驗值及建置腳本，再提交鎖檔。於可取得相依的準備環境使用 [cargo fetch](https://doc.rust-lang.org/cargo/commands/cargo-fetch.html) 的 `--locked --target x86_64-pc-windows-msvc` 備齊鎖定內容。交付離線環境時一併備妥相同工具鏈及對應快取或受控的本機來源。驗收使用 `--frozen`，缺件回報，不臨時更新鎖檔或連網。
4. T00 先只建立下表的檔案及其模組宣告。後續依序加入 `tests/reference/`、`src/qwen4/`、`src/cpu/` 和實際需要的狀態、規劃與派送模組。`build.rs`、`src/cuda/`、`cuda/` 和 `tests/workstation.rs` 留到 T03。每次新增相依都要重查鎖檔及 CPU 離線建置。

### T00 工作拆分

| 工作順序 | 檔案及責任 | 完成條件 |
| --- | --- | --- |
| 1 | `.gitignore`、`Cargo.toml`、`Cargo.lock`、`rust-toolchain.toml`、`src/lib.rs`、`src/main.rs`。`src/contract/` 下的 `error.rs`、`range.rs`、`identity.rs`、`source.rs`、`event.rs` | 先驗不追蹤權重、離線建置、受檢查的 u64、半開區間、錯誤物件與 N09 編碼。登記 `tests/offline.rs` |
| 2 | `src/storage/` 的 `path.rs`、`win32.rs`、`lease.rs`、`reader.rs`、`output.rs`。`src/cli/roots.rs` 及 `tests/` 下的 `support/fixtures.rs`、`fixtures/tiny.json`、`cases/roots.rs`、`cases/leases.rs` | 固定唯一來源與輸出。檢查雙根衝突、路徑越界、短讀、換檔、取消與釋放。正反例只用自建小檔 |
| 3 | `src/model/` 的 `profiles.rs`、`reader.rs`、`tiny.rs`、`safetensors.rs`、`view.rs`、`inventory.rs`。加 `tests/cases/tiny.rs` | `ModelReader.inspect` 解析兩個 JSON 和 Safetensors 目錄，獨立建帳，核對型別、形狀、軸順序、區間覆蓋、PLE 分塊與角色。得到 `ModelSpec` |
| 4 | `src/model/verify.rs`、`src/model/identity.rs`，擴充上述離線案例 | `ModelReader.verify` 在同一租約分段重算全部內容及每個張量的摘要，與固定版本比較。僅成功者取得 `VerifiedModel` |
| 5 | `src/cli/` 的 `args.rs`、`suite.rs`、`verify.rs`。`src/telemetry/` 的 `manifest.rs`、`events.rs`、`writer.rs`、`summary.rs` 及 `tests/cases/proof.rs`、`tests/verify.ps1` | 只接 `test tiny verify`。整合 K03 早期退出及 K04 期限。先暫存帳目，確認清理後按 K02 封存兩層清單，離線重跑得到相同 model_id |

驗收依 [F07](design/02-gguf.md#f07-模型身分與試算升級)。只升級 `inspected → verified`，不核發載入許可，清單、CSV 與模型來源均釋放後才可發布成功。輸出目錄另保護至整批發布，退出前也須歸還。T00 不將 BF16 展開成整模常駐副本。只能報告預定轉換與來源成本。

## 第一份測試清單

`test tiny verify` 已支援這份最小清單。測試清單與證據放在專案外。`model_dir` 指定模型根下固定的 `Tiny-Qwen4`，`inventory` 指向本機簽出的對照表。範例假定專案位於 `D:/src/LayerFerry/`，權重在其頂層 `models/Tiny-Qwen4/`。實際使用須替換本機絕對路徑。禁止輸入清單自行提供期望摘要。

```json
{
  "schema": 1,
  "scope": "verify",
  "profile": "tiny-qwen4-v1",
  "model_dir": "Tiny-Qwen4",
  "inventory": "D:/src/LayerFerry/docs/tiny-qwen4-tensors.csv"
}
```

- 五欄必填，拒絕未知、重複欄位及不符的目標。`inventory`、`--suite`、`--out` 須為本機絕對路徑，輸出用新目錄。`model_dir` 只接受固定字面值 `Tiny-Qwen4` 或一個明確的本機絕對目錄。唯讀 profile 隨檢查器建置，固定檔名、版本、三檔長度及摘要、CSV 摘要、映射規則、正反例和驗收限制。解析後展開成 [Y13](design/01-modules.md#y13-測試執行器) 的凍結清單，參考建置與 GPU 為不適用。
- T00 限制為清單與兩個設定檔每份 64 KiB，Safetensors 表頭及 CSV 各 1 MiB，巢狀深度 16、最多 1,024 個張量、每張量最多 8 軸。先驗剩餘長度與受檢查加乘，再配置緩衝。固定三檔另比精確長度。串流讀取每次最多 1 MiB。單次驗檔限 120 秒，另限結案 5 秒，輸出上限 16 MiB。所有上限在開始前凍結，逾限不得截斷後通過。
- [T00 識別碼](design/02-gguf.md#t00-識別碼對照)鎖定預期值。測試清單及工具版本另綁證據。改一個資料 byte、拿同長錯檔或轉置非對稱矩陣都須被拒。結構反例須直接測解析層，避免全檔雜湊提早發現而漏測結構。
- 另測重複 JSON 鍵、表頭長度溢位、重疊、缺口、越界、少一個 PLE 分塊、數字序錯置、錯誤摘要和驗證途中失去租約。負例必須命中預定階段及錯誤，沒有成功模型殘留。換目錄或 CSV 使用 CRLF 時 model_id 不變。

### 同一組 Tiny 的三種位置

| 測試清單的 `model_dir` | 額外參數 | 實際讀取的目錄 |
| --- | --- | --- |
| `Tiny-Qwen4` | 無 | `D:/src/LayerFerry/models/Tiny-Qwen4/`。由下例的執行檔位置決定專案根 |
| `Tiny-Qwen4` | `--models-root D:/Models` | `D:/Models/Tiny-Qwen4/`，不理會專案內是否還有副本 |
| `D:/models/tiny-qwen4-v1` | 無 | 直接讀既有三檔。另給 `--models-root` 須拒絕 |

基本驗檔三者只需準備其中一種。可攜包須在執行檔旁帶 `layerferry.portable`。自訂建置位置用明確來源，並給 `--project-root` 排除專案內輸出。若使用相同內容與規格，預期模型身分一致。每次獨立取得租約並檢查來源。T00 不要求建立 `shared/`、`source.json`、其他家族目錄或全庫索引。

### T00 預計怎麼驗收

下列 PowerShell 可用於 v0.1.0。完整準備和自動產生清單的方法見[本機驗檔](tiny-cpu.md#本機驗檔)。以專案根目錄為起點，已完成離線準備並把範例清單換成實際路徑。先 [建置 CLI](https://doc.rust-lang.org/cargo/commands/cargo-build.html)，再[執行測試](https://doc.rust-lang.org/cargo/commands/cargo-test.html)和獨立驗檔。

```powershell
cargo build --frozen --release --no-default-features --target x86_64-pc-windows-msvc --target-dir target/cpu --bin layerferry
cargo test --frozen --release --no-default-features --target x86_64-pc-windows-msvc --target-dir target/cpu --lib --test offline
cargo tree --frozen --no-default-features --target x86_64-pc-windows-msvc -e features
.\target\cpu\x86_64-pc-windows-msvc\release\layerferry.exe test tiny verify --suite D:\lf-tests\verify.json --out D:\lf-tests\t00-001
```

每步結束碼為 0 才執行下一步。`--lib --test offline` 限自建小檔、可重現反例和純算術。核對測試名稱和案例數，空集合不通過。從[相依樹](https://doc.rust-lang.org/cargo/commands/cargo-tree.html)與執行檔匯入表確認無 GPU 或外部推論依賴。獨立 T00 每次命令只跑一個完整批次，整合交付時另換新目錄重跑一次。保存 `manifest.json`、`events.jsonl`、`inventory.csv`、`diff.json`、`result.json`、`run.complete.json` 和 `batches/<batch_id>/batch.complete.json`，按[執行器規則](design/07-runtime.md#執行器證據與退出碼)分辨已知失敗、缺件及證據損壞。

範例最後一行是單次驗檔本體。整合交付由 `tests/verify.ps1` 各啟動一次相同的命令，依序使用 `t00-001`、`t00-002` 兩個全新輸出，另在同一個新建的 `%TEMP%/lf-<識別碼>/watch/` 下保存對應的外部程序紀錄。已做過單跑就改用未占用的目錄。監看程式只核對指定程序與退出狀態，不建立或修改受測資料夾。依 [K04](design/07-runtime.md#k04-驗檔期限與取消) 超時就暫停下一次驗收，先核對子程序退出及外部基線。

**第一批的完成條件。** 必須能說明 395 個 BF16、3 個 I64、334 個文字來源、33 個視覺及 31 個草稿來源，連續覆蓋 10,891,912 個資料 bytes。兩次乾淨執行的內容摘要與識別碼一致，負例通過，未結案讀取與持有的檔案租約都為零。交審時附建置版本、兩份結果路徑及一個錯檔示例。不得把這個結果標成模型可推論。

**另外報告。** S08-01 實檔搬移以兩個實體位置各取新租約。沒有第二份時記受阻，不能使單一來源的兩次驗檔失效，也不能認定另一顆磁碟的 direct 已通過。驗收人可依 K05 分別核發。

## T01 至正式雙卡的交付界線

v0.1.0 以獨立 Python 腳本建立 T01 參考，並以 `tiny infer` 讀取候選結果。正式驗收從 T01 改用 K06 測試清單 schema 2，獨立 T00 仍使用上面的 schema 1。參考程式、鎖檔、外部環境、輸入與輸出皆明列絕對位置。T01 的第一筆 Tiny 診斷用 `tests/reference/` 的獨立 CPU 路徑。只給 int64 的 `[[42]]`、位置 0、有效遮罩 `[[1]]`，停用自動 BOS 和快取，FP32 eager 觀察末列。期望一次 forward，M=1，零取樣、零強制輸出，取得 248,320 個有限 logits。保存形狀、摘要、最高分 ID 和中間層資料。這一筆只驗接線，完整 T01 仍需 [Y03](design/05-context.md#y03-兩條-cpu-參考) 和 [Y12](design/07-runtime.md#y12-參考環境與離線重建)。

**T02 先驗 CPU 計算。** 依 [Y07](design/08-verification.md#tiny-qwen4-數值對照與放行) 逐站比對嵌入、正規化、四路殘差、旋轉位置、GDN、QSA、PLE、路由、共享專家與輸出頭。單站可重放且故障能定位才串成整圖。先對照無快取與有狀態分塊，再驗 8,192 塊的 Y11、兩種布局摘要與計畫 schema 2 的混合派送反例。CPU 範圍要附 T09 報告，仍不能宣告 GPU 通過。

**T03 才打開 CUDA。** 依[建置與執行限制](design/07-runtime.md#rust-與-cuda-建置)驗 CUDA Toolkit 12.6 Update 3、MSVC 193x、cudarc 0.19.8、匯入庫與實際驅動。新相依與核心加入後重鎖、備妥離線快取，再重跑 CPU 建置和離線測試。GPU 建置示意如下，實機測試須有明確的工作站清單、模型目錄、裝置及資源限制。

```powershell
cargo build --frozen --release --no-default-features --features cuda --target x86_64-pc-windows-msvc --target-dir target/gpu --bin layerferry
cargo test --frozen --release --no-default-features --features cuda --target x86_64-pc-windows-msvc --target-dir target/gpu --test workstation --no-run
```

`--no-run` 只驗測試能連結。實際驗收要在工作站建置以新 suite_id 重跑 T00–T02，T00 前置要在這個套件重取兩份獨立證據。通過才進 T03。工作站測試驅動器依第 01 章 Y13 呼叫同一份 GPU 執行檔，`gpu` 目標驗到單卡，`dual` 驗到雙卡，最終以 `scope=workstation` 的 `all` 產生完整證據。不得引用 CPU 建置的成功批次。先證明單卡能正確載入 cubin、按第 04 章方向計算非方矩陣、回報非同步錯誤並歸還資源，再逐站核對 Tiny 全層。T04 加入 4+4、正反卡序、主機中轉與跨卡故障。

**T05–T09 與正式 Q8。** 保留同一引擎和相同計畫基線，每次只改一項分配，再做 Y10 十二格。通過工作站必要組、正式 P0 與 Z12 後，才按 [F05](design/01-modules.md#f05-雙卡基準與通過條件)驗 20+20 的 4,096 輸入及最多 128 輸出。首輪 Q8 的 256 選 8 專家留在各自 GPU，PLE 第二片只按列讀，完整常駐 KV。CPU 專家與舊 KV 外移分別在後續比較。

## 各量化版本的開工順序

**T00 的交付範圍維持不變。** 建立正式 GGUF 載入器時就保留逐張量編碼與每個投影各自的步幅。先以本機 Q8 走通正式流程，再沿用同一套 Rust 與 CUDA 工作分工。下表為建議順序，優先把 Q6、Q4 各做出可獨立驗收的版本。依賴以實際型別和測試證據判斷。缺某組大檔時仍可做合成測例和其他可用版本，不能把缺件當作通過。

| 批次 | 驗收的正式版本 | 要新增或重驗的項目 | 最小反例 |
| --- | --- | --- | --- |
| 6．基準 | 本機 UD-Q8_K_XL | F32、F16、BF16、Q8_0，136 bytes 表，Rust 參考與 CUDA 原編碼分塊投影 | 同名同長換檔。檔名含 Q6 的表仍要驗為 Q8_0 |
| 7a | UD-Q6_K_XL | 加入 Q6_K，先用每層三個投影同型的組合。重驗 Q8_0 共享、注意力與 HC 投影 | Q6_K 的高兩位、負比例、第二半塊或 210 bytes 步幅讀錯 |
| 7b | UD-Q6_K | 加入 Q5_K，驗第 15／16 層邊界、Q6_K 詞嵌入和混合 down | 把 gate 的步幅套給 down，核對專家 255 的末端 |
| 7c | UD-Q4_K_XL | 加入 Q4_K、IQ4_NL。先驗 72 bytes 表，再驗嵌入、Q6_K 輸出頭及第 15／16、23／24 層 | 以 Q4_K 讀 IQ4_NL 或用 Q8_0 列距查表 |
| 7d | UD-Q4_K_M、UD-Q4_K_S | 加入 IQ4_XS，兩組分別驗第 7／8 層，M 再驗 31／32。分別核對嵌入與輸出頭 | 同名位寬誤派 IQ4 核心，或專家數相同卻不符合 F06 的 bytes 比例 |
| 7e | UD-Q5_K_M、UD-Q5_K_XL、UD-Q5_K_S | 加入 Q5_1 的 96 bytes 表。M 驗 GDN 的 Q6_K 合併視圖，XL 驗 31／32，S 驗 7／8、15／16 | 用 Q5_K 代讀 Q5_1，錯用 136 bytes 步幅，或漏驗最後一段專家 |

**跨版配對另記。** 7a 的 Q6_K_XL 可先和 Q8 驗一般換版。7b 要驗本機 Q8 與 UD-Q6_K 共用 Q8_0 表，7d 要驗 UD-Q4_K_XL 與 UD-Q4_K_M 等列距異主幹。依 K18 將不同程序重載、同程序晚回呼和 P5 管理測例分列。若順序改變，以兩版已具當前建置下的 P2 證據為前提，不能拿一對代替另一對。

### 每批的交付與停點

1. **來源與布局。** 依 [Q01 量化輸入與共用計算圖](design/01-modules.md#q01-量化輸入與共用計算圖) 及 [Q02 分片與量化區塊](design/02-gguf.md#q02-分片與量化區塊) 建立本批版本清單。核對[八組對照表](qwen4-quantizations.csv)的固定修訂、第一片目錄摘要、兩片整檔長度與雜湊。逐檔驗輸入設定和 911+1 個張量。未取得完整來源時，只能交付格式與目錄層證據，不能以 CSV 作正式載入授權。
2. **無 GPU 的測試。** `tests/offline.rs` 先驗手算區塊、短讀、非法首軸、錯表與溢位，接著比獨立解碼器、非方矩陣方向及三個投影。依 [Q03 混合精度容量帳](design/03-placement.md#q03-混合精度容量帳) 和 [Q04 混合投影與解碼派送](design/04-experts.md#q04-混合投影與解碼派送) 核對全部切點及各層專家區間。只關閉 CUDA 就能重跑。保持 T00 的三檔及 T02 的 Y11 既有口徑。
3. **磁碟與狀態。** 依 [Q05 權重版本與序列隔離](design/05-context.md#q05-權重版本與序列隔離)、[Q06 多格式磁碟查表](design/06-model-placement.md#q06-多格式磁碟查表) 驗 36 列、4 KiB 跨塊、256 KiB 檔尾、快取關閉與衝突、取消、同表換主檔和錯誤續跑。只有直接讀取實測通過才核發該政策。512 個輸入位置必須對帳 8,192 個邏輯列及原順序。
4. **GPU 與整模。** `tests/workstation.rs` 在兩張卡各驗區塊與投影，依 [Q07 建置探測與失敗處置](design/07-runtime.md#q07-建置探測與失敗處置) 核對 cubin、符號、工作區和事件。再依 [Q08 分級驗收與數值對照](design/08-verification.md#q08-分級驗收與數值對照) 從獨立站到四層，加驗各編碼轉換邊界。首次整模使用與 Q8 相同的 20+20、全 GPU 專家、原片磁碟表及完整 KV。其他切點只作後續獨立比較。
5. **收尾。** 逐版保存來源、建置、卡序、計畫、探測、數值首差、檔案與配置帳、清理結果及 P2 六項判定。每批重跑新增與共用解碼器的離線案例，凡要在新建置宣告支援的版本均須重驗相應前置與整批，舊建置的結論保留原範圍。修改一個布局不准使原本拒絕的組合無條件通過。缺大檔、GPU 或完整數值參考時列出實際受阻步驟。只有全部必要項完成才列為已驗版本。

正式操作沿用 `inspect`、`plan`、`run`、`bench`。同一份組態換用已登錄的 `profile` 和配套來源清單。Q4、Q5、Q6 不另開 Cargo 功能或推論後端。其他來源須另行登錄並完成驗收。僅新增一份本機清單無法授權新版本。

### 多模型操作與交付示例

以下只表示**預定的參數和驗收結果**。完整介面見[模型選取介面](design/01-modules.md#模型選取介面)。例中的 `D:/lf-config/q4-m.json` 採第 01 章正式組態，profile 改為 `qwen4-35b-a3b-ud-q4-k-m`。試算讀取由目標建置在 P0 隔離探測後封存的離線硬體快照。明示盤點會完整讀取指定的雙片，例中 `account.json` 只列要核對的版本。正式執行仍須提交輸入與驗收所需的完整條件。

| 任務 | 預定命令片段 | 驗收重點 |
| --- | --- | --- |
| 查看預設模型庫 | `inspect --list` | 從執行檔推得專案根。只列候選、缺件及衝突。不得出現權重資料讀取 |
| 查看另一顆磁碟 | `inspect --list --models-root D:/Models` | 只列此根。不存在時回報錯誤，不改查上一個模型庫 |
| 確定一個版本 | `inspect --entry Qwen4-35B-A3B/UD-Q4_K_M` | 讀此版本的兩片目錄，按 S02 核對指向的 shared 表。若兩處都存在而尚未明列來源，要求明選 |
| 既有平放的 Q8 | `inspect --source D:/existing/q8/source.json` | 用第 02 章的獨立清單及同層兩片。無須搬檔。與明示模型根或 entry 混用須拒絕 |
| 驗完選定雙片 | `inspect --verify --entry Qwen4-35B-A3B/UD-Q8_K_XL` | 同一輸入契約分別用版本內第二片、`--verify --source` 平放清單及明選 shared 的版本清單各驗一次，核對兩片實際摘要、讀取 bytes 和 model_id。全程不建 CUDA context |
| 核對明列的實體檔長 | `inspect --account D:/lf-config/account.json` | 清單只含 `schema=1` 和 `entries` 陣列，例如明列 Q4 M、XL 兩個完整 entry。不得對未選模型讀內容。超保護額度只列部分結果 |
| 只對所選版本試算 | `plan --config D:/lf-config/q4-m.json --entry Qwen4-35B-A3B/UD-Q4_K_M --snapshot D:/lf-tests/p0-q4/snapshot.json` | 依 K12 分列工具、目標建置、卡序、能力與缺項。不得因庫中另有 Q6 就更改切點或記憶體帳 |
| 重載及比較 | `run` 與 `bench` 使用相同組態和同一選取鍵 | 實際執行重驗完整摘要、裝置、預算和租約，依版本分開保存。舊的試算不附載入許可 |

`D:/lf-config/account.json` 的示意內容如下。兩個版本必須已備妥，僅執行列舉無須此檔。

```json
{
  "schema": 1,
  "entries": [
    "Qwen4-35B-A3B/UD-Q4_K_M",
    "Qwen4-35B-A3B/UD-Q4_K_XL"
  ]
}
```

**加入一份副本時**，可使用 `Qwen4-35B-A3B/lab-copy/` 及該目錄的 `source.json`，其中第一片路徑從 `lab-copy/` 開始。若其 profile 與 `UD-Q4_K_M` 相同，只按 profile 查詢須報歧義。兩份可各自明選。移除副本後重新列舉，原版本的內容識別和相同條件下的預算應維持不變。

**加入一個新發行版本時**，先確認同一 Qwen4 架構、來源修訂、有序角色及完整摘要。相同標籤重新發行依 [K16 同標籤的新修訂](design/02-gguf.md#k16-同標籤的新修訂) 分配新鍵和目錄，不改綁舊版。補 `profiles.rs` 與第 02 章清單，再補第 03、04、06、07 章所缺的布局、成本、解碼、查表與能力。按第 05 章驗狀態隔離，第 08 章逐級驗收。相同內容的副本無須修改程式，使用 `-r2` 名稱也不會自動建立新的受信規格。跨架構模型只呈現未登錄狀態。

## 已核對和尚待驗證

- 2026-12-21 已實測 [Tiny 三檔、CPU 參考與 Rust 生成](tiny-cpu.md#驗證結果)。另有兩種離線算法核對的 [8,192 個量化塊](design/02-gguf.md#z08-量化邊界與固定對照)，尚待接到 Rust 混合精度路徑。
- 預設 PowerShell 沒有完整的編譯器路徑。已在局部環境用 Rust 1.99.1、MSVC 14.44、Windows SDK 10.0.26100.0 完成 CPU 建置及匯入表檢查。應使用 MSVC 的 `link.exe`。原先觀察到兩張 RTX 2080 Ti、運算能力 7.5 與驅動 610.62，CUDA 編譯、核心及裝置驗證仍待 T03。
- 參考環境採固定的 [Transformers 提交與 CPU 設定](design/07-runtime.md#y12-參考環境與離線重建)，獨立於全域 Python。[b11941 詞表問題](design/02-gguf.md#本機-b11941-詞表探測)只屬外部對照。正式 Q8 由 Rust 自行驗證詞表、原文分詞及固定 ID。

- 2026-12-21 已核對八個候選第一片的張量目錄、三種第二片的列格式和發行清單，重算每組 39 個切點。第一片與本機 Q8 的[輸入摘要和架構鍵](design/02-gguf.md#固定輸入識別的重算方式)相同，可沿用 L6 預期輸入。尚未在本機完整驗過這八組權重，也未執行區塊核心或整模測試。

**開工前文件複查。** 已對照 K01–K20 主責章、檔案首次使用階段和 53 組既有驗收編號。由固定描述重算兩個 X04 計畫向量、同形狀雙端核心鍵、Tiny 兩個布局摘要，以及三種 Q4 副本組合。依 Z10 展開磁碟變動後的六個相依格及彙整節點。這些結果只驗文件與資料間的一致性。本輪已在 Windows 測試持有檔案時的寫入與改名拒絕。完整逾期排空、實機切換、裝置釋放和正式模型推論仍待實測。