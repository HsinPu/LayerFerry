# LayerFerry 開發指南

- 本機原型使用 Python 3.10+、PyTorch 和 safetensors。套件與版本設定在 `pyproject.toml`。
- `src/layerferry/contract.py` 與 `bundle.py` 處理匯出格式和載入，`runtime.py` 實作推論，`cli.py` 提供 `verify` 和 `mixed-plan`。
- 在根目錄執行 `python -m pytest -q`。可用 `LAYERFERRY_TEST_BUNDLE` 指定測試資料。記錄 CUDA 測試是否跳過。
- 本機原型檔案可能尚未納入 Git。提交前以 `git status --short` 檢查，只加入本次變更。
