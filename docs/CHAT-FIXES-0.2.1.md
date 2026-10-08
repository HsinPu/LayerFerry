# LayerFerry 0.2.1 聊天可靠性修正報告

本頁保留 0.2.1 的交付紀錄。後續覆審發現的 SSE 首事件與草稿導覽問題已於 0.2.2 修正，現行行為與驗證見 [CHAT-FIXES-0.2.2.md](CHAT-FIXES-0.2.2.md)。

2026-10-08，Asia/Taipei。專案：C:/Users/win10/Desktop/LayerFerry。基準版本：0.2.0／4b801b0。三項修正對應本機審查報告 reports/REVIEW-0.2.0-20261008.md；原始失敗情境已在獨立 Chrome 與固定 HTTP 引擎重現。

## 已修正

| 審查項目 | 修正後行為 | 回歸證據 |
| --- | --- | --- |
| R1 持續串流一直延後保存 | 150ms 靜止等待，加上最長 1000ms 排程等待；持續 token 更新也會保存。慢速保存序列執行並合併最新待存快照，成功後清理已處理刪除 ID；隱藏分頁、pagehide、元件卸載另嘗試 flush。 | persistence.test.ts；stream-checkpoint-survives-reload |
| R2 錯誤 HTTP 200 清掉原回答 | 先驗證 body、SSE Content-Type 與第一個有效事件，再提交編輯／重試／重新生成對原回答的替換。HTML／JSON、空 body、空串流、格式錯誤／錯誤事件及僅 DONE 的回覆均在替換前拒絕。 | sse.test.ts；invalid-stream-keeps-original-and-future |
| R3 匯出無法還原的 JSON | 舊 JSON 格式保持相容，10 MiB 以內取消 500 對話／10000 訊息限制。較大的資料自動匯出單一 JSONL，按紀錄讀取，驗證來源 ID、計數與完整結尾後才新增副本。 | backups.test.ts；501-conversations-own-backup-roundtrip；large-jsonl-backup-and-atomic-restore |

IndexedDB schema 仍是 v1，對話不需搬移；匯入生成新 ID，保留原本紀錄，訊息內容、Context 排除與 metadata 可還原。損壞或缺少結尾的 JSONL 不新增任何部分對話。備份失敗有可讀錯誤，驗證完成前不下載檔案。

## 驗證

| 檢查 | 最終結果 | 證據 |
| --- | --- | --- |
| Python 完整回歸 | 349 passed；20.01s | .venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider |
| 前端單元 | 79 passed | npm.cmd test；8 個測試檔 |
| TypeScript／Vite 正式建置 | 通過 | npm.cmd run build |
| 隔離瀏覽器回歸 | 16 個流程通過 | web/test-results/chat/report.json、截圖 |
| 真實模型 OpenAI API | 8 項通過 | reports/chat-fixes-0.2.1-api.json |
| 真實模型網頁 | 6 項通過、無 pageerror | reports/chat-fixes-0.2.1-ui.json；reports/screenshots/chat-0.2.1-real.png |
| CPU/GPU 配置及計算模組 | 與 4b801b0 一致 | git diff；reports/chat-fixes-0.2.1-release.json |

新回歸覆蓋：持續 50ms/token 下的定期保存、刷新恢復 stopped 且不重送推理；錯誤串流保留既有回答與後續輪次；501 個對話自行匯出後匯入成 1002 個獨立副本；單一對話 10001 則訊息完整還原；12,000,000 bytes 中文／emoji 內容的 JSONL 單檔匯出及還原，並拒絕刪掉結尾紀錄的檔案。

前端固定 HTTP fixture 不載入模型、不做 GPU 推理，計數是測試單位；真實 tokenizer 與生成由另外的模型 API／網頁 smoke 驗證。Python 仍有一個既有 Starlette TestClient deprecation warning。SSE outgoing request 測試的舊假回覆僅有 DONE，已調整為含 finish_reason 的有效串流，和真實服務契約一致。

真實模型網頁預檢為 23 input tokens，實際 usage 為 23 input／8 output tokens；回答為「The capital of France is Paris. It」。測試刻意設輸出上限 8，截斷屬於 finish_reason=length，不是完整回答品質評測。重新整理後同一回答可恢復，Monitor／About 顯示 0.2.1 與原 CPU 混合設定。驗證完為 Idle／ready=true／queue_length=0，固定測試伺服器已清理，未修改使用者的瀏覽器對話。

## 使用與重跑

目前版本為 0.2.1，服務在 http://127.0.0.1:8082/。刷新舊頁面即可使用新前端；啟動檔與配置保留。Context=2048，OLMoE Q4_K_M，native8、75% decode misses 分配 CPU、overlap=true、GPU cache=2 GiB。這輪沒有調整推理速度、量化、採樣預設或 CPU/GPU 計算。

JSON 備份按資料量自動選擇 .json 或 .jsonl；JSON 匯入按鈕可以直接選取兩種檔案，不需要自行分割或拼接。普通 JSON 使用 layerferry.conversations／version=1；JSONL 使用 layerferry.conversations.stream／version=1，包含總數、對話 metadata、訊息及結尾紀錄。

```powershell
# 專案根目錄
.\test_layerferry.bat
.\.venv\Scripts\python.exe scripts/validate_live_api.py --report reports/chat-fixes-0.2.1-api.json
cd web
$env:LAYERFERRY_UI_REPORT = 'C:\Users\win10\Desktop\LayerFerry\reports\chat-fixes-0.2.1-ui.json'
npm.cmd run test:ui:real
```

## 邊界

- 定期保存能恢復最近完成提交的快照；尚未提交的最新 tokens 在刷新、斷電或強制關閉時仍可能丟失。pagehide 的非同步 flush 不作最後一次保存必定成功的保證。
- 有效第一個串流事件接收後發生的中斷，保留新回答的部分內容及未完成標記；沒有撤銷已受理的新回答。
- 一般 JSON 單檔上限 10 MiB；JSONL 每則紀錄上限 10 MiB。單則內容超過該邊界會明確拒絕匯出，不產生不可還原的成功備份。JSONL 完整還原仍需與對話資料量相應的瀏覽器記憶體。
- 舊的 oversized JSON 檔不會因副檔名改成 JSONL 就變成新格式；最新程式從本機紀錄匯出大型備份時會自動產生正確的 JSONL。
- 備份不含偏好設定；多分頁同時編輯的合併功能沿用既有限制。

## 本機提交

- 4fca041：串流保存 checkpoint。
- 0d7753b：有效 SSE 確認後才替換原回答。
- 19c3f3b：可還原的 JSON／大型 JSONL 備份。

發布標記、文件及真實驗證工具另作一個提交。沒有推送遠端。原始報告與截圖保留於本機 reports 和 web/test-results，產品程式及文件在 Git。

