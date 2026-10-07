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
