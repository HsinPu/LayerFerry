# LayerFerry 0.2.0 聊天功能交付報告

本頁保留 0.2.0 的交付紀錄。0.2.1 已修正三項資料可靠性問題；0.2.2 再完成 SSE 首事件與草稿導覽修正，現行行為與驗證見 [CHAT-FIXES-0.2.2.md](CHAT-FIXES-0.2.2.md)。

2026-10-08，Asia/Taipei。專案：`C:\Users\win10\Desktop\LayerFerry`。本輪完成 Context 管理、失敗對話恢復、對話管理與自動回歸。CPU/GPU 計算模組和 configs 與原版本一致，沒有做速度優化。

## 已交付

- `POST /api/token-budget`：使用實際模型 tokenizer 與 chat template 計算完整輸入，顯示預留輸出、有效 context、剩餘與超限 tokens。此端點不提交推理工作；超限預覽為 200／fits=false。
- Chat Completions 的超限統一為 HTTP400／`context_length_exceeded`。前端每次送出再檢查新預算；失敗保留草稿與附件，不把過長訊息加入對話。
- 伺服器在串流接收前拒絕的新輪次會標記為排除 Context；舊版保存的無 request ID 錯誤輪次也會排除，下一則問題可以繼續。
- 對話改名、確認刪除；訊息可編輯重送、重試、移除整輪、排除／納入 Context；回答可重新生成。編輯／重試舊輪次會替換後續訊息並先提示；驗證或 HTTP 接收失敗時保留原內容。
- JSON 備份所有本機對話及訊息 metadata，完整驗證後以新 ID 匯入副本，原紀錄保留；Markdown 匯出仍可用。IndexedDB schema v1 與既有紀錄相容，刪除會同步寫回儲存。
- Playwright 1.62.1 已鎖定為開發測試依賴；獨立無頭 Chrome 測試不使用使用者的瀏覽器紀錄。完整測試 bat 包含自動 UI 回歸。

## 驗證結果

| 檢查 | 結果 | 證據／重跑方式 |
| --- | --- | --- |
| Python 完整回歸 | 349 passed、無 skips，20.74s | `.venv\Scripts\python.exe -m pytest tests -q` |
| 前端單元 | 48 passed | `cd web; npm.cmd test` |
| TypeScript／正式建置 | 通過 | `npm.cmd run build` |
| 獨立瀏覽器回歸 | 12 個流程通過 | `npm.cmd run test:ui`；web/test-results/chat/report.json、截圖 |
| 真實模型 API | 8 項通過 | reports/chat-live-api.json |
| 真實模型網頁 | 6 項通過、無 pageerror | reports/chat-live-ui.json、reports/screenshots/chat-0.2-real.png |
| CPU/GPU 設定與計算模組 | 與 adc5e82 相同 | reports/chat-release.json；git diff 核對 |

Python 留有一個既有 Starlette TestClient deprecation warning。UI 回歸的固定 HTTP fixture 計數是測試單位；真實 tokenizer 由另外的模型 API／網頁檢查證明。

12 個瀏覽器流程覆蓋：超限草稿、送出前再次驗證、拒絕訊息後繼續、編輯／重新生成、重試 HTTP 拒絕時保留原回答、編輯舊輪次、Context 排除／移除與重載、改名／刪除的保存、JSON 匯入／非法檔案、附件計數、停止後下一次請求、手機版與 dialog。每個流程有獨立 browser context／IndexedDB，helper server 結束後已確認沒有遺留程序。

真實網頁送出 `What is the capital of France? Answer briefly.`：預檢 **23 input tokens**，實際 usage **23 input／8 output tokens**。輸出 `The capital of France is Paris. It`；測試刻意設 max_tokens=8，finish_reason=length。重新整理後回答可還原；Monitor／About 顯示 0.2.0 與實際 CPU 混合設定。這是功能證據，不作模型品質或速度排名。

## 使用

目前服務在 <http://127.0.0.1:8082/>，已重新載入 0.2.0，完成驗證後為 Idle／ready=true。

- CPU 啟動：根目錄 `start_layerferry_cpu.bat`；context 2048、2 GiB cache、native8、75% decode miss 分配 CPU、overlap=true。
- GPU-only 啟動：`start_layerferry.bat`。兩個啟動檔維持原設定；同一個 port 一次啟動一個服務。
- Chat 上方可以改名、刪除、匯出 Markdown、JSON 備份與匯入；每則問題下方有編輯、重試、Context 排除和移除整輪。
- Context 顯示包括對話、附件、下一則問題和預留輸出；超限會停用送出並說明調整方式，不自動裁剪。

```powershell
# 專案根目錄
.\test_layerferry.bat
# 先啟動實際服務，再驗證真實模型（會產生少量 tokens）
.\.venv\Scripts\python.exe scripts/validate_live_api.py --report reports/chat-live-api.json
cd web
npm.cmd run test:ui:real
```

自動 browser 測試需要已安裝 Chrome；其他已安裝的 Playwright browser 可用 LAYERFERRY_BROWSER_CHANNEL 指定。新環境以 setup_layerferry.bat／npm ci 安裝鎖定依賴。

## 資料範圍與後續

JSON 格式為 `layerferry.conversations`／version=1，限制 10 MiB、500 個對話、10000 則訊息；還原對話與訊息，瀏覽器偏好設定另外保留。多分頁同時編輯同一對話尚無合併功能。模型仍是 OLMoE GGUF；模型載入控制／其他模型 Adapter 留在後續階段。

程式與文件在 Git；模型、原始驗證 JSON、截圖與 browser test-results 按既有規則留在本機，未加入 Git。交付 receipt：reports/chat-release.json。
