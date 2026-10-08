# LayerFerry 0.2.4 監控恢復修正

日期：2026-10-08。對應 0.2.3 覆審 R1／P2：同一服務在網頁斷線期間新增超過一頁請求，恢復後漏掉中間紀錄，並可能保留已過期的摘要。審查基準為 5b01412；本次已採納並實作修正。

## 修正結果

監控每輪取得後端最近最多 200 筆摘要，超過 100 筆時讀第二頁。成功取得本輪分頁後，列表依本輪資料更新、按 sequence 排序與 ID 去重，淘汰不在近期視窗內的舊摘要；移除會阻止恢復後載入第二頁的首次 hydration 旗標。

任意一頁讀取失敗時不交付半份列表，保留前一份完整列表並顯示連線錯誤；下一輪重新讀取。兩頁仍檢查 instance_id 一致，一輪監控端點混用不同服務也會拒絕；跨重啟重置、About 即時刷新及草稿保留沿用 0.2.3 的處理。

隱藏分頁仍暫停輪詢，恢復可見後取得完整近期列表。超過 100 筆時，比原本持續只讀第一頁的模式，每輪多一次輕量摘要 HTTP 請求；最多兩頁，並非讀取無限歷史或重新推理。

OpenAI API、模型、CPU／GPU 推理核心與啟動參數未加入此次行為修改。

## 回歸證據

| 情境 | 修正前 | 修正後 |
|---|---|---|
| 初始 3 筆、斷線期間新增 150 筆 | 顯示 103／153 筆，漏 50 筆 | 完整顯示 153 筆，ID／順序符合後端 |
| 初始完成 205 筆、列表保留 200 筆，再新增 150 筆 | 漏 50 筆並保留 50 筆過期紀錄 | 完整顯示最近 200 筆，零缺漏／過期紀錄 |
| 隱藏期間新增 150 筆、恢復可見 | 原本仍只讀第一頁 | 暫停期間零輪詢，恢復完整最近 200 筆 |
| 第一頁成功、第二頁暫時 503，期間新增 150 筆 | 原模式沒有持續讀第二頁 | 保留前一份完整 200 筆，成功重試後更新到最近 200 筆 |

新增三項缺陷斷言在修正前失敗，重現小量／滿列表缺口及成功空快照仍保留舊列的行為。修正後新增或調整的監控單元案例共 23 項通過，包含空／99／100 筆、第二頁失敗重試、跨重啟分頁及舊服務相容。

四項新增瀏覽器流程使用真實本機 API／InferenceWorker 與 deterministic engine，同一服務、同一網頁恢復，不重新整理。逐項比較完整 ID 與順序，確認草稿保留。隱藏案例使用受控 document.hidden／visibilitychange，檢查 application handler，未聲稱已測試 OS 最小化或所有瀏覽器的背景節流。

| 本次驗證 | 結果 |
|---|---|
| 完整 Python 單元／契約 | 351 passed，20.13 秒；1 項既有 Starlette TestClient deprecation warning |
| 完整前端單元 | 117 passed，9 個檔案；其中監控 23 項 |
| TypeScript／Vite | 通過，288 modules；版本來源一致為 0.2.4 |
| HTTP fixture／Chrome | 27 項通過，包含原本 23 項及新增 4 項恢復流程 |
| 0.2.4 真實模型／Chrome smoke | 8 項通過：版本／設定、四端點 instance_id、實際預算、草稿導覽、串流與 usage、保存還原、Monitor、About |

真實模型以 temperature=0、seed=42、輸出上限 8 tokens 執行；prompt=23、completion=8，回答 `The capital of France is Paris. It`。這是功能 smoke，不是品質或速度基準。推理後 ready=true、Idle、queue=0。

## 重跑與本機證據

專案根目錄：

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

web 目錄：

```powershell
npm.cmd test
npm.cmd run build
npm.cmd run test:ui
```

真實服務就緒後另執行 `npm.cmd run test:ui:real`。固定 fixture 不載入模型或執行 CUDA，僅停止自己建立的程序樹；本輪確認沒有遺留 fixture 程序。

本機證據未納入 Git：

- `reports/REVIEW-0.2.3-20261008.md` 與 `reports/review-0.2.3-20261008/history-reconnect.json`：修正前審查與重現；舊重現腳本預期缺陷存在，不是新版驗收工具。
- `reports/monitor-fixes-0.2.4-browser.json`：27 項流程及四項 historyEvidence，缺漏／過期紀錄均為 0。
- `reports/screenshots/monitor-0.2.4-*.png`：小量、滿列表、恢復可見與第二頁失敗恢復截圖。
- `reports/monitor-fixes-0.2.4-live-ui.json`、`reports/screenshots/chat-0.2.4-*.png`：新版真實模型證據。
- `reports/monitor-fixes-0.2.4-release.json`：最終提交、狀態、版本與檔案雜湊。

修正提交為 `5e9f8d3`（fix(monitor): refresh complete request history）。版本與文件另作本機提交，沒有推送遠端。原始碼、測試與文件提交；模型、DLL、報告 JSON、截圖與其他本機執行產物依既有 ignore 規則保留本機。

8082 已依原 `configs/hybrid-native.yaml` 重新啟動 0.2.4：OLMoE Q4_K_M、context 2048、GPU packed cache 2 GiB、原生 CPU 8 threads、decode miss 的 75% 分配給 CPU、overlap 開啟。既有網頁重新整理後可載入新的監控程式。

未執行全新 Windows 安裝、長時間 soak、完整 context／品質／速度矩陣或所有瀏覽器測試；Flash-Next、MTP、DFlash、TP、多 GPU 等延後功能未納入此次修正。
