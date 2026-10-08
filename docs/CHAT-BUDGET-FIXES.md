# LayerFerry 聊天預算重啟修正

日期：2026-10-08。對應 0.2.4 覆審 R1／P2；審查基準為 `7ea399def3827e84c7fed40dd3de649f797d81d4`。狀態：已採納，實作與本輪自測通過；未進行另外的獨立覆審。

## 修正結果

服務重啟後，Chat 會對未修改的草稿重新取得 token 預算。增加 context 後不再被舊的超限判斷鎖住送出；縮小 context 後顯示新的容量與超限結果。對話、草稿與輸出 token 上限不需要為了更新預算而更動。

`web/src/pages/ChatPage.tsx` 將 monitor 接受的 instance ID 與 About 的模型 metadata 組成預算服務識別。`web/src/hooks/budget.ts` 把此識別納入 snapshot key；識別改變時舊 snapshot 不再顯示，既有 effect cleanup 取消舊請求並排定新預覽。既有 aborted 檢查會忽略延遲抵達的成功結果及錯誤，不覆蓋新服務的預算。

相同模型 metadata、不同 instance ID 仍會刷新。沒有 instance ID 的舊服務則在 About 更新模型 metadata 後刷新，沿用原本的 30 秒 About 更新週期；無法靠缺少識別的回應立即判斷服務重啟。正常穩定的 monitor polling 不會反覆請求相同預算。

送出前仍另外進行即時 API preflight。此次修改未變更 OpenAI／token-budget API 契約或推理核心。保留既有 0.2.4 版本與 hybrid-native 設定；這是目前工作樹的修正，尚未 commit 或 push。

## 缺陷與回歸證據

修正前新增的定向瀏覽器測試，在「相同 model ID、context 從 256 增大到 1024」失敗：About 已更新，Chat 預算仍停留在舊容量。原覆審另有容量增大、縮小的 API／頁面比對。修正後六個新流程均納入完整 test:ui。

| 新情境 | 修正後結果 |
| --- | --- |
| context 256 → 1024；相同 model ID／草稿 | 自動顯示 1024，預算 fits=true，送出啟用 |
| context 1024 → 256；相同 model ID／草稿 | 自動顯示 256，預算 fits=false，送出禁用 |
| context 384 與整份 model metadata 不變；新服務計數改變 | 依新 instance ID 重新計算，輸入由 355 更新為 483，送出禁用 |
| 舊服務省略 instance ID；相同容量但 revision／計數改變 | About 刷新後依新 metadata 重新計算 |
| 舊成功回應在新預算完成後才交付 | 舊請求 AbortError，交付舊回應後仍保留新預算 |
| 舊錯誤回應在新預算完成後才交付 | 舊請求 AbortError，舊錯誤不覆蓋新預算 |

六項均保留同一 Chat 畫面與原草稿，不重新載入頁面、不修改草稿，也不送出推理。每個情境重啟後新增一次預算請求；後续穩定 polling 沒有重複預覽。

測試服務使用固定計數單位，而非實際模型 tokenizer。舊服務測試對 browser-visible monitor JSON 省略 instance ID，以受控 Date.now 加速原有 30 秒 About 週期。延遲測試先取得並緩衝真正的舊 HTTP 回應，再以 fetch wrapper 延後交付，驗證不合作的非同步回應也不會污染新 snapshot。另確認取消原因是 effect cleanup 的 AbortError，而非預算 API 的 10 秒 TimeoutError。

## 本輪驗證

| 檢查 | 結果 |
| --- | --- |
| Python／API 契約 | 351 passed，19.91 秒；1 個既有 Starlette TestClient/httpx 棄用警告 |
| 前端單元 | 117 passed，9 個檔案 |
| TypeScript／Vite 建置 | 通過，288 modules |
| 定向預算瀏覽器流程 | 6 passed |
| 完整 HTTP fixture／Chrome | 33 passed，含原 27 項與新增 6 項 |
| 現有真實模型／Chrome smoke | 8 項通過 |
| Git diff --check | 通過；變更僅含相關原始碼、測試與文件 |

真實 OLMoE Q4_K_M 的 smoke 使用 prompt 23 tokens、輸出上限 8 tokens，得到 `The capital of France is Paris. It`，completion=8。預覽與生成 usage 一致，並檢查草稿導覽、回答保存／重新載入、Monitor 和 About。這是功能測試，沒有宣稱品質或效能提升。

現有 8082 服務保持同一 instance ID `e3a3871c13c147b69070f47c273282d5`；結束時 ready=true、Idle、queue_length=0。實際服務已提供新的 `/assets/index-BJvc9wPl.js`，沒有重載 GPU 模型。既有頁面重新整理即可載入修正；重新整理依原設計會清除尚未送出的草稿。未留下 HTTP fixture 測試程序。

## 重跑

在專案根目錄：

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

在 web 目錄：

```powershell
npm.cmd test
npm.cmd run build
npm.cmd run test:ui:budget
npm.cmd run test:ui
npm.cmd run test:ui:real
```

真實 smoke 需要已就緒的模型服務；可用 LAYERFERRY_UI_REPORT 指定報告路徑。HTTP fixture 工具僅停止自己建立的程序樹，使用新的 browser context，不修改使用者的既有瀏覽器資料。

## 本機證據與範圍

本機證據位於 Git ignored 的 `reports/chat-budget-fix-20261008/`：

- `before-fix.json`、`before-fix.png`：本輪修正前失敗。
- `focused-browser.json`：六個定向流程。
- `browser.json`：完整 33 項及 budgetEvidence；延遲案例包含明確的 AbortError 原因。
- 六張 budget 流程截圖：容量更新、相同 metadata、舊服務與延遲回應。
- `live-ui.json`、`live-chat.png`、`live-monitor.png`：真實模型 smoke。
- `verification.json`：版本、基準 HEAD、測試數、新 bundle 雜湊／服務狀態、fixture 清理結果與未提交狀態。

原覆審保留於 `reports/REVIEW-0.2.4-20261008.md`；原重現腳本預期缺陷存在，不能當作修正後的驗收工具。

未重做乾淨機器安裝、其他瀏覽器、長時間壓力或模型品質／速度矩陣。跨重啟測試使用真實 HTTP 程序與 deterministic engine；真實 GPU 模型完成另一次 smoke，未用它反覆重啟或變更 context。
