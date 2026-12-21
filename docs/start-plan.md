# LayerFerry 開工計畫

2026-12-21 · 設計待審。**第一批只交付 Windows x64 上的 Tiny Qwen4 離線驗檔工具（T00）。** 成功時回答檔案是否正確、每個張量在哪裡，以及哪些會參與文字推論。此時還沒有載入後端，也不產生 logits。

[架構總覽](architecture.md) · [八章與驗收索引](architecture.md#詳細設計與驗收索引) · [十二項複查](architecture.md#開工前十二項核對) · [固定三檔](design/02-gguf.md#tiny-qwen4-來源與張量驗證) · [398 筆來源清單](tiny-qwen4-tensors.csv)

## 開發順序

| 交付 | 最小可驗證結果 | 何時停下 |
| --- | --- | --- |
| 1．T00 驗檔 | [84 bytes 小檔](design/02-gguf.md#t00-小檔與拒絕測例)可先測解析。固定三檔驗出 398 筆、334 筆啟用及唯一的 model_id，錯檔有明確首因 | 缺工具先處理建置。缺權重可完成小檔測試，T00 保持受阻 |
| 2．T01 參考 | 先重建合成 52 列與六個負例。隔離的 CPU 參考從 `[42]` 開始，完成五組 Tiny 案例及有狀態對照 | 缺相依套件、權重映射不明或兩次重建不符，停止發布參考包 |
| 3．T02 候選 | 獨立 C++ CPU 依序驗算子、FP32 全圖與專家 down 的 Q8_0 混合組 | 任一首差先縮成固定輸入和單一算子。不能拿候選替自己建立答案 |
| 4．T03–T04 | 單卡全層，再雙卡 4+4，驗反向卡序與主機中轉 | 缺能力或峰值無法控制，保留已驗範圍 |
| 5．T05–T09 | 從 T04 分別測 CPU 專家、磁碟 n-gram 表、KV 外移，再驗 12 種組合，T08 草稿選配 | [Y14](design/08-verification.md#y14-必要驗收矩陣) 工作站必要項未齊，不能進入正式整模雙卡驗收 |
| 6．正式 Q8 | 原始兩片、詞表及算子另驗。獨立站、單層、連續四層通過後，才做 P2 的 20+20 整模實測 | 正式 P0、[Z12](design/08-verification.md#z12-正式-q8-從算子到四層) 或 Tiny 工作站任一受阻均停在 P2 之前 |

前五批依[測試節點](design/01-modules.md#z10-可獨立執行的測試節點)排程。正式 P0 的來源、詞表探測與 Q8-A 可獨立提早做。第 6 批的 Q8-B、C、D 需 Q8-A 及 Y11 Tiny，Q8-E 再等三個單層與 T04。首輪以文字和命令列為限。圖形介面、服務、視覺輸入、速度比較和 1M 長文均在本輪範圍外。

## 第一批怎麼做

**建置基線提案。** C++20、[Visual Studio 2022 的 x64 工具組 v143](https://cmake.org/cmake/help/v3.25/generator/Visual%20Studio%2017%202022.html)、Windows SDK、CMake 3.25 以上及 [CTest](https://cmake.org/cmake/help/v3.25/manual/ctest.1.html)。CLI 使用 Windows CNG 計算 SHA-256。JSON 由隔離的解析模組接收事件，先驗重複鍵再建物件。建議用 nlohmann/json 的 [SAX 鍵事件](https://json.nlohmann.me/api/json_sax/key/)，在每層物件分別追蹤已解碼鍵。T00 無須 CUDA、llama.cpp、Python 執行期或 GPU。

首選解析器版本為 [nlohmann/json v3.12.0](https://github.com/nlohmann/json/releases/tag/v3.12.0)。已核對下列來源，尚未納入專案。首個建置變更須鎖定該提交與原始檔，保留授權文字。指定含 `single_include/nlohmann/json.hpp` 與 `LICENSE.MIT` 的本機目錄，配置時核對內容，禁止自動抓取未鎖定版本。

| 來源檔 | bytes | SHA-256 |
| --- | ---: | --- |
| [單一標頭](https://github.com/nlohmann/json/blob/55f93686c01528224f448c19128836e7df245f72/single_include/nlohmann/json.hpp) | 953,436 | `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63` |
| [授權文字](https://github.com/nlohmann/json/blob/55f93686c01528224f448c19128836e7df245f72/LICENSE.MIT) | 1,076 | `46a65cffd1ea955132d95a8dd921640714a8d6b537d2e4e482d31145ae95b603` |

| 工作順序 | 檔案及責任 | 完成條件 |
| --- | --- | --- |
| 1 | `CMakeLists.txt`、`cmake/`、`include/layerferry/`、`tests/unit/` | 可離線建置 CLI 和測試。先驗受檢查的 u64、半開區間、錯誤物件與 N09 編碼 |
| 2 | `src/storage/`、`tests/fixtures/` | 同一唯讀租約從檢查保持到驗證結束。測路徑越界、短讀、換檔、取消與釋放，正反例只用自建小檔 |
| 3 | `src/model/` 的 `ModelReader.inspect` | 解析兩個 JSON 和 Safetensors 目錄，獨立建帳，核對型別、形狀、軸順序、區間覆蓋、PLE 分塊與角色。得到 `ModelSpec` |
| 4 | `ModelReader.verify`、`tests/integration/` | 同一租約分段重算全部內容及每個張量的摘要，與固定版本比較。僅成功者取得 `VerifiedModel` |
| 5 | `src/cli/`、`src/telemetry/` | 只接 `test tiny verify`。保存執行清單、帳目、首差、退出碼、清理結果及完成清單，離線重跑得到相同 model_id |

驗收依 [F07](design/02-gguf.md#f07-模型身分與試算升級)。只升級 `inspected → verified`，不核發載入許可，所有租約釋放後才能完成。T00 不將 BF16 展開成整模常駐副本。只能報告預定轉換與來源成本。

## 第一份測試清單

以下是**待實作**的最小 CLI 契約。清單與證據放在專案外。`model_dir` 指向已備妥的固定三檔，`inventory` 指向本機簽出的對照表。示例路徑和目錄名稱可換，禁止輸入清單自行提供期望摘要。

```json
{
  "schema": 1,
  "scope": "verify",
  "profile": "tiny-qwen4-v1",
  "model_dir": "D:/models/tiny-qwen4-v1",
  "inventory": "D:/src/LayerFerry/docs/tiny-qwen4-tensors.csv"
}
```

- 五欄必填，拒絕未知、重複欄位及不符的目標。路徑須為本機絕對路徑，輸出用新目錄。唯讀 profile 隨檢查器建置，固定檔名、版本、三檔長度及摘要、CSV 摘要、映射規則、正反例和驗收限制。解析後展開成 [Y13](design/01-modules.md#y13-測試執行器) 的凍結清單，參考建置與 GPU 為不適用。
- 建議首輪限制為清單與兩個設定檔每份 64 KiB，Safetensors 表頭及 CSV 各 1 MiB，巢狀深度 16、最多 1,024 個張量、每張量最多 8 軸。先驗剩餘長度與受檢查加乘，再配置緩衝。固定三檔另比精確長度。串流讀取每次最多 1 MiB。單次驗檔限 120 秒，輸出上限 16 MiB。所有上限在開始前凍結，逾限不得截斷後通過。
- [T00 識別碼](design/02-gguf.md#t00-識別碼對照)鎖定預期值。測試清單及工具版本另綁證據。改一個資料 byte、拿同長錯檔或轉置非對稱矩陣都須被拒。結構反例須直接測解析層，避免全檔雜湊提早發現而漏測結構。
- 另測重複 JSON 鍵、表頭長度溢位、重疊、缺口、越界、少一個 PLE 分塊、數字序錯置、錯誤摘要和驗證途中失去租約。負例必須命中預定階段及錯誤，沒有成功模型殘留。換目錄或 CSV 使用 CRLF 時 model_id 不變。

**預計操作。** 以下 PowerShell 示意以儲存庫根目錄為起點，假設 `LF_JSON_ROOT` 指向含上表兩個原始相對路徑的本機目錄，清單已填入實際路徑。現階段儲存庫尚無建置檔、測試程式或執行檔。

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON -DLF_JSON_ROOT=D:/deps/json-3.12.0
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error -L '^offline$'
.\build\Release\layerferry.exe test tiny verify --suite D:\lf-tests\verify.json --out D:\lf-tests\t00-001
```

每步結束碼為 0 才執行下一步。CTest 的 `offline` 標籤限自建小檔與純算術。T00 每次命令只需一個完整批次，整合交付時另換新目錄重跑一次。保存 `manifest.json`、`events.jsonl`、`inventory.csv`、`diff.json`、`result.json` 及最後發布的完成清單，按[執行器規則](design/07-runtime.md#執行器證據與退出碼)分辨已知失敗、缺件及證據損壞。

**第一批的完成條件。** 必須能說明 395 個 BF16、3 個 I64、334 個文字來源、33 個視覺及 31 個草稿來源，連續覆蓋 10,891,912 個資料 bytes。兩次乾淨執行的內容摘要與識別碼一致，負例通過，未結案讀取與持有的檔案租約都為零。交審時附建置版本、兩份結果路徑及一個錯檔示例。不得把這個結果標成模型可推論。

## 下一批看到什麼

T01 的第一筆 Tiny 診斷用 `tests/reference/` 的獨立 CPU 路徑。只給 int64 的 `[[42]]`、位置 0、有效遮罩 `[[1]]`，停用自動 BOS 和快取，FP32 eager 觀察末列。期望一次 forward，M=1，零取樣、零強制輸出，取得 248,320 個有限 logits。保存形狀、摘要、最高分 ID 和中間層資料。這一筆只驗接線，完整 T01 仍需 [Y03](design/05-context.md#y03-兩條-cpu-參考) 和 [Y12](design/07-runtime.md#y12-參考環境與離線重建)。

## 已核對和尚待驗證

- 已從固定上游三檔重算來源帳及識別碼，並用兩種離線算法核對 [8,192 個量化塊](design/02-gguf.md#z08-量化邊界與固定對照)。尚無引擎執行或推論結果。
- 2026-12-21 的工作環境可找到 Git 與 Python 3.12.10，當前 PowerShell 找不到 `cmake`、`ctest`、`cl`。開工先查開發者命令環境和已有安裝，再決定需補哪些工具。
- 本機全域 Transformers 5.17.0 和相關套件尚不符合候選參考環境。T01 另建離線環境，不就地升級。正式 Q8 的 [b11941 詞表問題](design/02-gguf.md#本機-b11941-詞表探測)仍待相容建置實測，不阻擋 T00。
