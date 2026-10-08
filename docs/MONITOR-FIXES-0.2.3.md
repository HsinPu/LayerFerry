# LayerFerry 0.2.3 監控重啟修正

日期：2026-10-08。對應第一版覆審 R1／P2：保留瀏覽器頁面、重新啟動後端後，新請求被舊服務的序號排到後方，紀錄達 200 筆時甚至完全不見。

## 修正結果

四個自有監控端點 `/api/status`、`/api/metrics`、`/api/requests`、`/api/about` 都包含頂層 `instance_id`。識別碼在 `create_app` 建立時產生，同一服務內不變，新服務有新 UUID。OpenAI `/v1/models`、文字 Chat Completions、SSE 與 token 用量格式沿用既有契約。

網頁僅在確認服務識別碼改變時重置監控狀態：舊請求、效能樣本、未更新的狀態及 About 不再沿用；重新取得最近最多 200 筆摘要及第二頁，About 不必等原本 30 秒快取到期。服務內仍按單調序號排序並更新同 ID 的狀態。

短暫 HTTP 錯誤會保留同一服務已取得的資料。若重啟剛好發生在兩頁之間，或一輪輪詢的端點回覆來自不同服務，拒絕合併並於後續輪詢重試；不讓不同服務的序號／cursor 混用。若新服務只有部分端點成功，未取得的新資料顯示等待狀態，不繼承上一個服務的值。

對話、IndexedDB、採樣偏好及 App 管理的未送出草稿未加入監控重置，重啟測試也確認草稿仍在。網頁可讀取未提供 instance_id 的舊服務；但可靠重啟識別需要新版後端。

## 回歸與實機驗證

| 驗證 | 結果 |
|---|---|
| 完整 Python 單元／契約回歸 | 351 passed；新增 2 個服務識別契約案例 |
| 完整前端單元回歸 | 108 passed，9 個檔案；新增 14 個監控狀態與分頁案例 |
| TypeScript／Vite 正式建置 | 通過；Python、pyproject、前端與 lockfile 版本皆為 0.2.3 |
| 獨立 HTTP fixture／Chrome 流程 | 23 項通過；原本 21 項聊天流程加 2 項真實後端重啟流程 |
| 已重新載入的真實模型／Chrome smoke | 8 項通過；含四個監控 API 識別碼一致、聊天、token 預算、草稿導覽、保存還原、Monitor 與 About |

新增 API 案例在修正前都因缺少 instance_id 失敗；修正後契約回歸通過。Python 仍有 1 項既有 Starlette TestClient deprecation warning，沒有因此新增或更新依賴。

兩項重啟瀏覽器流程保留同一個網頁與 browser context，只停止並重建自己建立的 HTTP fixture：

1. 舊服務 3 筆紀錄，重啟後 1 筆請求：列表只含新請求；另模擬 requests 端點短暫 503，確認錯誤期間仍保留舊紀錄。
2. 舊服務完成 205 筆、網頁保存 200 筆，重啟後完成 150 筆：列表完整載入新 150 筆、最新在前，確認第二頁 cursor=51 被讀取。

兩項都確認 About 即時刷新及草稿保留，沒有操作使用者既有瀏覽器資料。跨重啟分頁、不同識別碼的輪詢結果、全端點失敗、部分成功及舊版相容情況另由單元測試驗證。

實機 smoke 的固定英文測試使用 temperature=0、seed=42、輸出上限 8 tokens，實際 prompt=23／completion=8。回覆到上限即停止；這是功能驗證，不是速度或模型品質評估。

## 重跑與證據

在專案根目錄執行：

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

在 web 目錄執行：

```powershell
npm.cmd test
npm.cmd run build
npm.cmd run test:ui
```

實際模型服務就緒後執行 `npm.cmd run test:ui:real`。固定 fixture 不載入模型或執行 CUDA；真實 smoke 需 8082 的模型服務。

本機證據（不提交原始 JSON／截圖）：

- `web/test-results/chat/report.json` 與同目錄重啟截圖。
- `reports/monitor-fixes-0.2.3-browser.json`：交付時保存的瀏覽器流程報告副本。
- `reports/monitor-fixes-0.2.3-live-ui.json` 與 `reports/screenshots/chat-0.2.3-*.png`。
- `reports/monitor-fixes-0.2.3-release.json`：最終提交、檔案雜湊、服務識別碼、狀態與驗證結果。

## 交付範圍

修正提交：`9859871`（fix(monitor): reset data after server restart）。版本、文件及真實 smoke 驗證工具另作發布提交。原始碼與文件納入 Git，模型、DLL、截圖、runtime artifacts 仍按既有規則只留本機，沒有推送遠端。

本機服務已依同一份 `configs/hybrid-native.yaml` 重新啟動：OLMoE Q4_K_M、context 2048、packed cache 2 GiB、原生 CPU 8 threads、decode misses 的 75% 分配到 CPU、overlap 開啟。一般啟動腳本與 CPU 啟動腳本沿用原設定；此次未優化推理核心。

仍未執行全新 Windows 安裝、長時間 soak、完整模型品質或效能矩陣。多 GPU、Flash-Next、MTP、DFlash 與多分頁聊天合併等已延後功能不在本次修正範圍內。
