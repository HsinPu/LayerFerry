# LayerFerry 0.2.2 聊天修正報告

2026-10-08，Asia/Taipei。專案：C:/Users/win10/Desktop/LayerFerry。基準：0.2.1／51233c7。兩項修正對應覆審 reports/REVIEW-0.2.1-20261008.md 的 LF021-01、LF021-02。

## 已修正

| 問題 | 修正後行為 | 證據 |
| --- | --- | --- |
| LF021-01：錯誤 SSE 首事件仍可能替換原回答 | 完整驗證第一個 assistant choice 後才受理編輯／重試。usage-only、錯誤 role、錯誤 index、空 delta、未知 finish_reason 等在替換前拒絕，原回答及後續輪次維持完整。usage 僅在 finish 後接受一次；結束後的 content、重複 usage 會拒絕。 | sse.test.ts、request.test.ts、invalid-stream-keeps-original-and-future（包含 IndexedDB 核對） |
| LF021-02：查看 Monitor／About 會遺失草稿與附件 | App 按對話 ID 保存文字、附件、讀檔狀態及錯誤。切頁／切對話可恢復各自草稿；送出前檢查失敗仍恢復到原對話；晚到的附件結果維持原對話，刪除對話後忽略其結果。 | 新增 5 個隔離瀏覽器流程；真實模型網頁另驗證 Monitor／About 導覽 |

Context 預覽與送出共用 composeDraft，包含附件內容。成功送出會清空該對話草稿。IndexedDB schema、既有對話、JSON／JSONL 備份格式及採樣預設維持原設定。

先加入會失敗的回歸再修正：新增 SSE 情境在原程式有 15 項失敗；草稿導覽測試重現實際空字串與預期完整文字不符。原覆審與本輪 RED 證據分別保留於 reports/review-0.2.1-20261008/、reports/chat-fixes-0.2.2-draft-red.json。RED 報告的 passed=false 是修正前證據，不是本版最終結果。

## 最終驗證

| 檢查 | 結果 | 證據／重跑方式 |
| --- | --- | --- |
| Python 完整回歸 | 349 passed；20.14 秒 | .venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider |
| 前端單元 | 94 passed，8 個測試檔 | web：npm.cmd test |
| TypeScript／Vite 正式建置 | 通過 | web：npm.cmd run build |
| 隔離 Chrome 回歸 | 21／21 通過 | reports/chat-fixes-0.2.2-browser.json；web/test-results/chat/report.json |
| 真實模型 OpenAI API | 8／8 通過；49.078 秒 | reports/chat-fixes-0.2.2-api.json |
| 真實模型網頁 | 7／7 通過，pageerror=0 | reports/chat-fixes-0.2.2-ui.json；reports/screenshots/chat-0.2.2-real.png |
| 實際服務與測試程序 | 0.2.2、Idle、ready=true、queue_length=0；無 e2e/server.py 遺留 | reports/chat-fixes-0.2.2-release.json |
| 模型／計算／配置 | 與 51233c7 一致；Python 僅更新版本標記 | git diff；release receipt |

新增的 5 個瀏覽器流程：draft-navigation-and-send、independent-conversation-drafts、preflight-draft-restores-after-navigation、pending-attachment-stays-with-original-chat、deleted-chat-ignores-late-attachment。既有串流 checkpoint、無效串流、重試、Context 管理、501 個對話備份、12 MB JSONL 原子還原、取消後再次送出及手機版回歸仍通過。6 張修正情境截圖保存於 reports/screenshots/chat-fixes-0.2.2-*.png。

隔離 HTTP fixture 不載入模型，計數是固定測試單位；真實模型測試另用 OLMoE GGUF。實際網頁預檢為 23 input tokens，生成 usage 為 23 input／8 output tokens，回答為「The capital of France is Paris. It」。測試刻意設 max_tokens=8，截斷是輸出上限；重新整理後回答完整恢復。這是功能驗證，沒有作品質或速度排名。Python 留有 1 個既有 Starlette TestClient deprecation warning。

## 使用與邊界

服務已用原配置重啟為 0.2.2，網址 http://127.0.0.1:8082/；舊頁面刷新後載入新前端。模型仍是 OLMoE-1B-7B-0924-Instruct Q4_K_M，Context=2048，CPU 原生 ggml_quant、8 執行緒、75% decode cache misses 分配 CPU、overlap=true、GPU expert cache=2 GiB。啟動檔及 CPU/GPU 計算未調整。

- 未送出草稿保留於本次瀏覽器分頁的記憶體；切頁／切對話可恢復，重新整理或關閉分頁會清除。草稿不包含在 IndexedDB 與對話備份。
- 有效 assistant 首事件受理後發生中斷，仍保留新的部分回答與未完成標記；此次修正保障未受理的異常首事件不能替換原紀錄。
- SSE 驗證對應本引擎的文字 n=1 契約；未新增工具呼叫、多 choice 或其他供應商串流格式。
- 多分頁同時編輯、強制關閉時最後一份未提交 token 快照等既有限制，沿用 0.2.1 報告。

## 重跑

```powershell
# 專案根目錄：Python、前端、建置及隔離瀏覽器
.\test_layerferry.bat
# 先啟動原配置的實際服務，再跑真實模型驗證
.\.venv\Scripts\python.exe scripts/validate_live_api.py --report reports/chat-fixes-0.2.2-api.json
cd web
$env:LAYERFERRY_UI_REPORT = 'C:\Users\win10\Desktop\LayerFerry\reports\chat-fixes-0.2.2-ui.json'
npm.cmd run test:ui:real
```

## 本機提交與交付

- 5d5c750：assistant 首事件與 SSE 順序驗證，附單元及瀏覽器回歸。
- d1a289f：按對話保存草稿與附件，附 5 個導覽及非同步邊界回歸。
- 版本標記、文件與真實網頁驗證工具另作發布提交。

程式及文件在 Git；原始 JSON、截圖及 test-results 按既有規則留在本機。最終提交、工作目錄狀態、報告雜湊及服務狀態記錄在 reports/chat-fixes-0.2.2-release.json。沒有推送遠端。
