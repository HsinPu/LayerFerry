# 第一版收斂：Qwen3.8-Flash-Next

2026-10-08，第一版僅支援 Qwen3.8-Flash-Next；計算數學、量化精度、context／cache 和速度參數保持原 Flash profile。

## 驗收項目

- [x] Registry、設定及 GGUF loader 拒絕其他模型，明確傳入舊 adapter 也無法繞過。
- [x] EngineConfig、default.yaml、安裝下載、CLI 與一般啟動皆預設 Flash-Next。
- [x] 下載工具只接受 Flash catalog；舊模型／CPU 啟動檔與驗證 CLI 回報停止支援。
- [x] 舊程式、設定、catalog、資料與報告保留；不刪除或搬移模型。
- [x] README、AGENTS、架構、模型儲存及 API 文件同步；舊交付報告標示歷史狀態。
- [x] 完整 Python／前端／build／瀏覽器回歸。
- [x] 完整 Q2_0 模型的實際生成、單一模型 discovery、舊 ID 拒絕與卸載。

第一輪針對設定、來源、Flash 小模型 layout、明確 adapter、舊架構拒絕及 lifecycle 的測試：104 passed。實測與完整驗收结果補充於下方；尚未完成的檢查不視為通過。

歷史數學模型／CPU kernels 繼續供共用 backend 測試使用，沒有正式 runtime 支援入口；後續若恢復其他模型，必須作明確範圍變更並重新驗證。

## 自動回歸證據

- Python：404 passed，1 項既有 Starlette/httpx deprecation warning；本機 `reports/flash-next-support/v1-full-tests.log`。
- 前端：117 passed；TypeScript 與正式 Vite build 通過。
- 瀏覽器：33 個真實 HTTP fixture 流程通過；本機 `web/test-results/chat/report.json`。這些不執行 GPU，完整模型另測。
- 初輪文件檢查：41 個本機連結存在；舊模型目錄／catalog 仍存在，沒有刪除或搬移。

完整模型驗證以新預設 `scripts/validate_model.py --case greeting` 通過；`v1-real-model.json` 的 passed／completed 均為 true，server thread stopped，engine Unloaded、ready=false、error=null。

## 完整模型與實際網頁

- 無明確 `--config` 的通用驗證命令使用新的 `default.yaml`，完整載入 446.70 秒。
- `/v1/models` 僅列 `layerferry-qwen38-flash-next-q2`；OLMoE／Qwen3 舊 ID 均 404。
- 中文 SSE 回答 `你好！很高兴见到你。\n\n有什么`；13 prompt／8 completion tokens，finish_reason=length（8 token 上限），收到 usage／[DONE]，請求 205.77 秒。
- `/health`、`/v1/models`、`/api/about`、`/api/metrics`、`/` 均 200。
- 完整模型正在運行時，實際 Chrome headless 導覽 Chat／Monitor／About；正確 adapter、FP32、context 512、CPU expert disabled，無 page errors。未從瀏覽器新增生成。
- 測試完成正常卸載，8083 已關閉；GPU 回到約 405 MiB 桌面基線。
- 本機收據：`reports/flash-next-support/v1-real-model.json`、`v1-live-ui.json`、`v1-live-about.png`、`v1-retired-launchers.json`；全部由 Git 忽略。

速度與大 context／完整品質限制沿用 Flash-Next 參考實作；未改模型 forward、反量化、cache 或原 Flash profile。原生 256K／CPU hybrid／MTP／DFlash 不列入本版支援。此處記錄模型範圍收斂的驗收結果；GitHub 發布狀態以倉庫提交為準。
