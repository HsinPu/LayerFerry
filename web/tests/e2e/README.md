# 自動聊天回歸與真實引擎 smoke

0.2.4：先 `npm.cmd ci`、`npm.cmd run build`，再 `npm.cmd run test:ui`。預設使用已安裝 Chrome；可用 LAYERFERRY_BROWSER_CHANNEL 指定其他已安裝的 Playwright browser，Python 預設專案 `.venv`。根目錄 test_layerferry.bat 已包含這項檢查。

現有 33 個自動流程包含原本 21 項聊天回歸：草稿／附件跨頁面與對話保留、導覽後 preflight 失敗恢復、延遲附件保持原對話、刪除後忽略延遲附件，以及串流 checkpoint、不合規串流保留原回答／後續訊息、501 個對話及 12 MB JSONL 備份還原。首事件錯誤涵蓋 usage-only／錯誤 role／錯誤 index／空 delta／未知 finish_reason。兩項保留瀏覽器頁面的真實 HTTP fixture 重啟流程包含 3 筆舊紀錄轉 1 筆新請求、205 筆舊紀錄轉 150 筆新請求，以及短暫 503 保留紀錄、重啟後第二頁載入、About 即時刷新與草稿保留。證據見 docs/MONITOR-FIXES-0.2.3.md。

0.2.4 的四項 history.cjs 流程在同一服務新增 150 筆 API 請求，驗證小量／滿 200 筆列表的斷線恢復、隱藏後恢復，以及只讓第二頁失敗後重試。逐項比較完整 ID 與順序，確認零缺漏、零過期紀錄、保留草稿，失敗期間保留前一份完整列表。隱藏案例使用受控 document.hidden／visibilitychange 模擬，檢查暫停輪詢與恢復 handler，不宣稱已測試 OS 最小化或所有瀏覽器的背景節流。restart.cjs 與 history.cjs 僅停止自己建立的 fixture 程序樹。證據見 docs/MONITOR-FIXES-0.2.4.md。

budget.cjs 新增六個流程：相同 model ID 的 context 增大／縮小、model metadata 完全相同但 token 計數改變、沒有 instance ID 的舊服務更新模型設定、延遲成功結果及延遲錯誤。在同一 Chat 畫面保留原草稿，核對新 API 與頁面的 prompt/context/送出狀態，且不觸發推理。舊服務案例以受控 Date.now 加速既有 30 秒 About 刷新週期；延遲案例先完成真實 HTTP 回應，再用 fetch wrapper 延後交付，以驗證取消後的非合作回應也會被忽略。確認舊請求的 AbortError 來自 effect cleanup，而非 10 秒 timeout。可用 `npm.cmd run test:ui:budget` 只跑這六項，完整 `test:ui` 亦包含它們。證據見 docs/CHAT-BUDGET-FIXES.md。

真實模型網頁 smoke 另驗證草稿跨 Monitor／About。執行 `npm.cmd run test:ui:real`，可用 LAYERFERRY_UI_REPORT 指定報告絕對路徑，截圖依實際版本命名。

run.cjs 每個流程建立獨立 browser context、IndexedDB 與本機隨機 port 的固定 HTTP fixture。server.py 的計數是測試固定單位，沒有宣稱是真實模型 tokenizer；不載入模型、不執行 CUDA。覆蓋超限草稿、送出前再次驗證、拒絕歷史恢復、編輯／重試／重新生成、舊輪次替換、排除／移除、保存／刪除、JSON 備份還原／非法檔案、附件、取消後下一請求與手機版。每個流程獨立，保存截圖與 report.json 至 web/test-results/chat。

以下保留早期真實引擎手動檢查紀錄。最新真實模型 API／計數證據見 docs/CHAT-REPORT.md。

# 真實引擎網頁 smoke

在實際引擎啟動後，開啟 `http://127.0.0.1:8082/`。此流程使用真實模型，沒有模擬回答。

1. 確認 Chat、Monitor、About 都可以用 Tab / Enter 操作；模型未就緒時送出停用，斷線有明確提示。
2. About 核對 model ID、GGUF 量化、revision、有效 context、GPU / RAM 和 capability；複製 URL / ID。
3. Chat 以 `temperature=0.6, top_p=0.95, top_k=20, max_tokens=16, seed=42` 送出短問題；確認逐步串流、最後 usage 與 tok/s。
4. Shift+Enter 換行，Enter 送出；較長回答按停止，確認標為未完成並可繼續下一次生成。
5. 新對話 / 切換 / 匯出 Markdown，重載頁面後確認已保存對話、參數與主題。
6. 文字附件不超過 1 MiB；超限、非 UTF-8、二進位檔案有可讀錯誤。超 context 使用引擎實際 tokenizer 的錯誤。
7. Monitor 與同時執行的 API 請求核對 web / api 來源、排隊、速度、訪問分母與權重快取；無感測值顯示 N/A。
8. 桌面、窄螢幕和兩種主題檢查；隱藏分頁後確認輪詢暫停，回到分頁後繼續。

自動單元檢查：`npm.cmd test`。正式建置：`npm.cmd run build`。開發代理：`npm.cmd run dev`，指向本機 8082。

實作階段已用背景瀏覽器檢查桌面 / 行動 breakpoint、淺深主題、Shift+Enter、未就緒、N/A 與 API 斷線狀態。

2026-10-07 真實整合檢查完成：網頁 Enter 送出得到 `Hello.`（3 output tokens，max_tokens=4），usage 與引擎速度顯示正常；max_tokens=8 的另一個請求在 `A computer` 後停止，標為回答可能不完整。重載後兩個對話、停止標記與個人參數仍存在，可切換回已完成回答。Monitor 顯示實際 GPU / CPU / RAM、web / api 來源、取消記錄與每次請求的快取訪問分母。About 實際 GGUF Q4_K_M / context=2048 與複製 API URL 已核對，瀏覽器無 console error。

真實 API 自動驗證使用 `scripts/validate_live_api.py`：OpenAI SDK 非串流、SDK SSE、原始 SSE（實際文字 / usage / DONE）、Context HTTP400、取消後 worker 釋放與下一請求全部通過。證據為 `reports/live-api.json`、`reports/live-ui.json` 與 `reports/screenshots/ui-*.jpg`。取消只檢查自己的 request ID，允許其他 API 客戶端執行。

真實整合階段內建瀏覽器不可用，因此透過 CUA 的獨立 Chrome 測試分頁驗證；使用者既有 Strata / LiteLLM 分頁與服務保持運行。
