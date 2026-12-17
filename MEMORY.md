# LayerFerry 設計紀錄

- 專案已清空重設。Strata 作為外部參考，尚未選定 LayerFerry 的執行後端。
- 比較 Strata 時需區分模型格式、啟動器與實際引擎。主程式碼目錄的 BUILD.json 無法單獨識別另行安裝的引擎。
- 雙卡啟動參數只能證明請求使用兩張卡。驗證時須核對實際分配與運算紀錄。依據見[架構調查](docs/architecture.md)。
