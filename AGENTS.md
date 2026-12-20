# LayerFerry 開發規範

- 重新設計以[架構與驗收計畫](docs/architecture.md)、[模組契約](docs/design/01-modules.md)和[實驗矩陣](docs/research.md)為基礎。先評估 llama.cpp / GGML，後端尚未定案。設計中的介面、目錄及組態皆未實作。
- 更新 [Strata 對照](docs/strata-audit.md)時固定上游提交，依[清單](docs/strata-modules.csv)重算全部路徑歸屬與摘要，核對原始碼行號及各章驗收。分開記錄上游、套件與本機服務版本。
- 變更執行條件時核對[資源與恢復](docs/design/07-runtime.md)。調整[小模型](docs/design/08-verification.md)時同步重算 [P1 參考值](docs/p1-reference.csv)，驗證離散結果、容差及故障首次分歧位置。
- 調整設計時同步核對模型視圖、配置帳、專家所有權與序列提交。使用同一個 4,096+128 案例串接八章，保留各章驗收編號。區分離線試算、後端代管與 LayerFerry 可控制的能力。
- 改動跨章規則時，從[設計索引](docs/architecture.md#跨章設計索引)確認 F01–F20 的主責章節和原驗收編號。先更新定義再核對引用、例外及量測條件。區分固定重放、自由生成和停止注入。改動 Q8 抽查時保留來源、向量生成式、解碼精度和首個分歧點。
- 專案以 MoE 為主。依[模型分配契約](docs/design/06-model-placement.md)分開記錄檔案來源、常駐位置及計算者。調整[逐張量分配表](docs/q8-placement.csv)時，按分片目錄驗證物理區間及每種方案的加總。Qwen4 的 PLE 磁碟查表不適用於所有模型。
- 先讀 README.md 與 MEMORY.md。修改配置或功能時同步說明與驗收方法，實質程式變更採語意化版本。
- 只提交本次變更，不自動推送。量測資料須標明模型、執行檔、硬體及測試條件，避免提交模型權重。
- 容量資料採 bytes，展示採 GiB。更新 [Q8 調查](docs/qwen4-workstation.md) 時核對逐層加總、每卡餘額與外移 KV，分開標示估算、設定及執行期證據。
