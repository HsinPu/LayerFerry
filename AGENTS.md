# LayerFerry 開發規範

- 依[架構與驗收計畫](docs/architecture.md)、[模組契約](docs/design/01-modules.md)和[實驗矩陣](docs/research.md)設計 Windows x64 的 Qwen4 MoE 單一引擎。採 Rust + CUDA。Strata、llama.cpp、GGML 只作研究。目前已提供 [Tiny CPU](docs/tiny-cpu.md) 的 `tiny infer`、`test tiny verify` 和 Rust 函式庫。正式雙片、CUDA 和其他驗收命令仍在規劃。

- 一個 Cargo 套件，Rust 管理模型、CPU 算子、預算、調度與提交。預設 CPU，T03 起以 `cuda` 啟用 cudarc、Driver API、cuBLAS 與預編譯核心。變更[建置](docs/design/07-runtime.md#rust-與-cuda-建置)時重驗 CPU 無 CUDA 依賴，工作站用同建置重跑前置。獨立 Python 參考只用於測試。
- 提交前執行 `cargo fmt --all --check`、`cargo clippy --frozen --all-targets --no-default-features -- -D warnings` 與 `cargo test --release --frozen --no-default-features`。備妥固定三檔時另跑 `cargo test --release --frozen --test tiny -- --ignored`。更動數值路徑時依[參考重跑方法](docs/tiny-cpu.md#獨立數值對照)保留原生和穩定選擇兩組結果，禁止用候選回填參考。
- 更新 [Strata 對照](docs/strata-audit.md)時固定上游提交，依[清單](docs/strata-modules.csv)重算全部路徑歸屬與摘要，核對原始碼行號及各章驗收。分開記錄上游、套件與本機服務版本。
- 變更執行條件時核對[資源與恢復](docs/design/07-runtime.md)。調整[合成小模型](docs/design/08-verification.md)時同步重算 [P1 參考值](docs/p1-reference.csv)，驗證離散結果、容差及故障首次分歧位置。
- [Tiny Qwen4](docs/architecture.md#tiny-qwen4-測試順序) 是第一個外部權重測試。變更來源時重算檔案、路由、PLE 與狀態測例，依 [Z01–Z12](docs/architecture.md#開工前十二項核對)核對[來源清單](docs/tiny-qwen4-tensors.csv)、識別碼與量化摘要，獨立保存 CPU 參考。Tiny 不替代兩片 Q8 驗收。
- 修改 [Y01–Y14](docs/architecture.md#tiny-十四項驗收補充) 時同步核對主責章、切票與放行矩陣，區分 CPU 子集、雙卡必要組及選配。[開工計畫](docs/start-plan.md)從 T00 開始，規劃中的 CLI 不列作已能執行。
- 調整設計時同步核對模型視圖、配置帳、專家所有權與序列提交。使用同一個 4,096+128 案例串接八章，保留各章驗收編號。區分離線試算、外部歷史資料與 LayerFerry 實測證據。
- 改動跨章規則時，從 [F01–F20](docs/architecture.md#跨章設計索引)、[N01–N15](docs/architecture.md#十五項複查決策)及[X01–X14 跨章補充](docs/architecture.md#十四項跨章補充) 核對主責章節與驗收編號。先改定義再核對引用與反例，尤其是歷史範圍、運算和交付版本、在途資源回收。
- P2 分別核對重放、停止注入與自然滿長。比較放置時固定邏輯轉型與輸出位置，KV 編碼差異另驗。改動 Q8 抽查時保留來源、向量生成式、精度和首個分歧點。
- 輸入限 Tiny Qwen4 三檔及明列的正式 Qwen4 MoE 雙片。依[模型分配契約](docs/design/06-model-placement.md)分開記錄檔案來源、常駐位置及計算者。調整[逐張量分配表](docs/q8-placement.csv)時，按分片目錄驗證物理區間及每種方案的加總。正式 PLE 從原始第二片按列讀取。
- [目錄與檔案分工](docs/architecture.md#專案目錄與模型管理)依 S01–S08 分批建立。只有明確執行 `tools/fetch-tiny.ps1` 時才準備三檔，Rust 對根 `models/` 只讀，`src/model/` 管來源，`src/qwen4/` 管計算。修改路徑或版本規則時同步核對 [S02](docs/design/02-gguf.md#s02-模型目錄與版本選取)、[S06](docs/design/06-model-placement.md#s06-權重路徑與共用分片)、[S07](docs/design/07-runtime.md#s07-建置與模型生命週期)、[S08](docs/design/08-verification.md#s08-測試目錄與多模型驗收) 及[開工順序](docs/start-plan.md#建立目錄與模型庫的順序)。首批放檔前先檢查 Git 排除、索引和發布內容。
- 依 [K01–K20](docs/architecture.md#模型庫與開工前二十項核對)核對根判定、證據發布、量化布局、盤點與換版。變更 X04 時重算兩個計畫及雙端核心向量，分開判定單版 P2 和 K18 配對。修改磁碟規則時查 K17 的相依格，不能用歷史批次替代本次路徑驗證。
- 修改[量化清單](docs/qwen4-quantizations.csv)時依 [Q01–Q08](docs/architecture.md#qwen4-moe-量化支援)固定發行修訂、核對目錄和配對表，逐張量重算三投影、表列距、主幹及 39 個切點。發行方雜湊、整檔實驗與執行證據分開保存。
- 先讀 README.md 與 MEMORY.md。修改配置或功能時同步說明與驗收方法，實質程式變更採語意化版本。
- 只提交本次變更，不自動推送。量測資料須標明模型、執行檔、硬體及測試條件，避免提交模型權重。
- 容量資料採 bytes，展示採 GiB。更新 [Q8 調查](docs/qwen4-workstation.md) 時核對逐層加總、每卡餘額與外移 KV，分開標示估算、設定及執行期證據。
