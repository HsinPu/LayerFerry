# LayerFerry 開發規範

- 重新設計以[架構與驗收計畫](docs/architecture.md)、[模組契約](docs/design/01-modules.md)和[實驗矩陣](docs/research.md)為基礎。先評估 llama.cpp / GGML，後端尚未定案。設計中的介面、目錄及組態皆未實作。
- 調整設計時同步核對模型視圖、配置帳、專家所有權與序列提交。使用同一個 4,096+128 案例串接六章，保留各章驗收編號。區分離線試算、後端代管與 LayerFerry 可控制的能力。
- 專案以 MoE 為主。依[模型分配契約](docs/design/06-model-placement.md)分開記錄檔案來源、常駐位置及計算者。調整[逐張量分配表](docs/q8-placement.csv)時，按分片目錄驗證物理區間及每種方案的加總。Qwen4 的 PLE 磁碟查表不適用於所有模型。
- 先讀 README.md 與 MEMORY.md。修改配置或功能時同步說明與驗收方法，實質程式變更採語意化版本。
- 只提交本次變更，不自動推送。量測資料須標明模型、執行檔、硬體及測試條件，避免提交模型權重。
- 容量資料採 bytes，展示採 GiB。更新 [Q8 調查](docs/qwen4-workstation.md) 時核對逐層加總、每卡餘額與外移 KV，分開標示估算、設定及執行期證據。
