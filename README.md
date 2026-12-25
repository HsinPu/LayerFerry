# LayerFerry

**v0.2.8-dev.48.4** [完整選列與封存隔離](docs/cuda-lab.md#v028-dev484)：Z07 區分完整組差異與殘缺封包；原生 QSA 診斷寫入避開其實際使用的封存輸入。

**v0.2.8-dev.48.3** [Z07 與 T09 判定](docs/cuda-lab.md#v028-dev483)：有效的尾鍵數值差異仍封存為 FAIL；T09 分開讀取原始觀察與依賴狀態。工作站子集不授予正式 T03。

**v0.2.8-dev.48.2** [工作站證據聯驗](docs/tiny-cpu.md#v028-dev482)：各選列方式的實測失敗與上游阻擋分開列報；讀取回執、封存目錄及 Windows 執行檔路徑的防護不改變預設推論或正式 T03 條件。

**v0.2.8-dev.48.1** [證據讀取防護](docs/tiny-cpu.md#v028-dev481)：先驗固定 NPY 布局再讀陣列；重放只解析同一份已核摘要的回執。不改推論、參考值或 T03 條件。

**v0.2.8-dev.48** [原生相容聯驗](docs/tiny-cpu.md#v028-dev48)：在獨立工作站 CPU 診斷中重放原生視窗，並核對 FP32、Q8、Y03 與尾鍵。一般推論及正式 T03 條件不變。

**v0.2.8-dev.45** [工作站前置判定](docs/cuda-lab.md#v028-dev45)：36 項必要格、跨批重驗與唯讀 T09 診斷。只核對當前工作站 CPU 前置子集，不授予正式單卡或發布資格。

**v0.2.8-dev.42** [工作站載入後故障、寫入中斷與原生尾鍵](docs/cuda-lab.md#v028-dev42)。只支援固定 Tiny 診斷，非通用快取搬移；原生選列差異仍保留。

**v0.2.8-dev.39** [工作站錯檔、映射與全列診斷](docs/cuda-lab.md#v028-dev39)。四個短案例與強制長例逐列重算輸出投影；不是完整上游模型逐列一致，也不放行正式 T03。

**v0.2.8-dev.36** [Z05–Z07 工作站檢查](docs/cuda-lab.md#v028-dev36)：雙端 CPU 專家派送、留存預算、QSA 有效尾鍵轉換。不是雙 GPU 執行，也不是通用原生快取匯入器。

**v0.2.8-dev.33** [工作站 Y07 整合檢查](docs/cuda-lab.md#v028-dev33)：LM Head 全詞表、受控停止、錯誤回滾與四種切段重放。僅限 Tiny；[T02 缺口](docs/start-plan.md#v028-dev33) 未結案。

**v0.2.8-dev.30** [工作站 Y07 CPU 逐站驗收](docs/cuda-lab.md#v028-dev30)：新增 QSA、路由與共享專家、RAM PLE。同一工作站執行檔，不是 CUDA 逐站或正式 T03 資格。

**v0.2.8-dev.27** [工作站 Y07 CPU 逐站驗收](docs/cuda-lab.md#v028-dev27)：HC、RoPE、GDN 共用同一支工作站執行檔，僅供固定 Tiny 實驗，非 GPU 逐站驗收。

**v0.2.8-dev.24** [工作站 Y06 與 Y07 首批](docs/cuda-lab.md#v028-dev24)：分離提交與 Tiny 狀態，核對 CPU 權重載入、Embedding 和 34 個 RMSNorm 站。未新增模型或核發 T03。

**v0.2.8-dev.21** [多模型擴充準備](docs/multi-model-plan.md#dev19dev21-實作與驗證)：內部模型描述、靜態註冊與分段計算介面。仍只接受固定 Tiny Qwen4，未增加模型、CLI 參數或 CUDA 一般推論。

**v0.2.8-dev.18** [工作站 Y11 長例](docs/cuda-lab.md#v028-dev18)：同檔 CPU 混合精度固定續段與自由生成，穩定 261/261、原生 256/261。未放行正式 T03。

**v0.2.8-dev.17** [工作站 Y11 短例](docs/cuda-lab.md#v028-dev17)：僅八層路由專家 down 量化為 Q8_0；固定 CPU 實驗，不改一般推論或 GPU 整圖。

**v0.2.8-dev.16** [工作站短序列驗證](docs/cuda-lab.md#v028-dev16)：原生與穩定短例均通過，四種切法逐位置比對。長例原生資格仍失敗，未放行 T03。

**v0.2.8-dev.15** [工作站 Rust 長序列狀態](docs/cuda-lab.md#v028-dev15)：同檔 CPU 觀察九項狀態，穩定組 139 個位置兩種切法一致；原生上游失敗，未放行 T03。

**v0.2.8-dev.14** [工作站參考資格](docs/cuda-lab.md#v028-dev14)：雙環境 Y12 重建成功；Y03 穩定參考合格，原生在 2052 失敗，未放行 T03。

**v0.2.8-dev.13** [工作站前置子集](docs/cuda-lab.md#v028-dev13)：`lab cuda plan` 預覽 schema 3 身分。新批串接驗檔、P1 和 CPU 雙選列對照，未放行 T03。

**v0.2.8-dev.12** [工作站單檔整合測試](docs/cuda-lab.md#v028-dev12)：`--features cuda` 的 `layerferry.exe` 支援 `lab cuda list`、`lab cuda budget GPU-UUID` 與固定八步診斷。`tiny infer` 仍為 CPU；預設建置不啟用 CUDA。

**v0.2.8-dev.11** [CUDA 與 NVML 顯存校準](docs/cuda-lab.md#v028-dev11)：核對 PCI 和 UUID，按較小值保留安全空間。僅 GPU 實驗建置需 System32 NVML，CPU 入口不變。

**v0.2.8-dev.10** [GPU 反覆載入](docs/cuda-lab.md#v028-dev10)：每卡同一程序三輪長短混合，逐輪核對 arena 配置與釋放。顯存統計口徑仍需釐清。

**v0.2.8-dev.9** [同程序多請求](docs/cuda-lab.md#v028-dev9)：隔離 GPU 例程每卡一次載入、依序執行 32 次短請求，逐次清空狀態並與新程序比較。尚非對外服務。

**v0.2.8-dev.8** [GPU 受控停止](docs/cuda-lab.md#v028-dev8)：兩個停止 ID 各驗第 1、4、8 步，停止後不再回送。僅 CUDA 實驗例程。

**v0.2.8-dev.7** [GPU 分段提交](docs/cuda-lab.md#v028-dev7)：4096 輸入按 1、127、512 列提交，兩卡分開驗證，128 個輸出及分數一致。仍為隔離實驗。

**v0.2.8-dev.6** [GPU 同卡長例重試](docs/cuda-lab.md#v028-dev6)：兩張卡各自完成正常與半途回滾對照。原生相容性仍未通過。

**v0.2.8-dev.5** [GPU 固定長例](docs/cuda-lab.md#v028-dev5)：兩卡各自完成 4096 輸入與 128 生成，穩定參考 50/50、原生 48/50。仍是隔離 CUDA 實驗，正式 CLI 為 CPU。

**v0.2.8-dev.4** [隔離 GPU 八步生成](docs/cuda-lab.md#v028-dev4)：固定 Tiny、起始 ID 42，單卡裝置回送與第 5 步重試。非通用提示詞介面，`tiny infer` 仍用 CPU。

**v0.2.8-dev.3** [隔離式 GPU 八層單步](docs/cuda-lab.md#v028-dev3)：兩張 RTX 2080 Ti 分別從固定 Tiny 權重算出 `42 → 14510`，含中斷重試。僅 `cuda-graph-lab`，非連續生成，正式 `tiny infer` 仍用 CPU。

**v0.2.8-dev.2.1** [顯存交接測試](docs/cuda-lab.md#v028-dev21)：八組固定殘差的裝置內傳輸與中斷重試。不是 GPU 整圖，`tiny infer` 仍用 CPU。

**v0.2.8-dev.2** [GPU 工作區與提交前檢查](docs/cuda-lab.md#v028-dev2)：兩卡分開驗證狀態副本、保護區、失敗重試與舊游標拒絕。使用測試資料，非八層推論。

**v0.2.8-dev.1** [GPU 邊界算子](docs/cuda-lab.md#v028-dev1)：已實測 Embedding、HC、PLE 和最終混合器到 LM Head 的投影與選詞。尚未完成八層串接，`tiny infer` 仍只用 CPU。

**v0.2.7** [MoE 隔離實驗](docs/cuda-lab.md#v027)：逐卡驗證八層路由、Top-8、共享專家和合併。尚未串接 GPU 整圖，`tiny infer` 仍用 CPU。

**v0.2.6** [QSA、KV Cache 隔離實驗](docs/cuda-lab.md#v026)：兩張卡分別驗證第 3、7 層的穩定選列、因果前綴與裝置快取。`tiny infer` 仍為 CPU。

**v0.2.5** [GDN 單層 GPU 實驗](docs/cuda-lab.md#v025)：六層分別使用固定 Tiny 權重與公式輸入，逐站對照。`tiny infer` 仍為 CPU。

**v0.2.4** [自製 CUDA 算子](docs/cuda-lab.md#v024)：`cuda-ops` 另編譯 sm_75 RMSNorm、SiLU 和 RoPE。僅逐卡合成對照，未接入 `tiny infer`。

**v0.2.3** [CUDA 隔離實驗](docs/cuda-lab.md)：兩張 RTX 2080 Ti 已分別通過初始化、顯存、傳輸和 cuBLAS FP32 矩陣對照。`tiny infer` 仍只用 CPU，不是雙卡協同推論。

LayerFerry 是為 Windows x64 本機 **Qwen4 MoE** 設計的推論引擎。**從 v0.1.0 起，已能用 Rust 在 CPU 載入 [Tiny Qwen4](https://huggingface.co/tiny-random/qwen4-moe)，接收 token ID 並逐步生成。** 這個模型使用隨機權重，適合驗證整個計算流程，輸出沒有可用的對話語意。

**v0.1.34** [CPU 實驗基準](docs/tiny-cpu.md#v0134-cpu-實驗基準)：穩定選列為數值主對照；原生差異獨立保留。僅允許通過判定後做隔離裝置實驗，未放行 T03 或發布。

**v0.1.33** [CPU 收尾](docs/tiny-cpu.md#v0133-cpu-收尾)：Rust 協調驗收、v2 封存續跑、同分定位及連續請求監測。穩定組通過，原生長例未過，尚未放行 CUDA。

**v0.1.30** [CPU 雙模式驗收、續跑與測速](docs/tiny-cpu.md#v0130-cpu-基準與續跑)：短例 31/31，完整穩定 50/50、原生 48/50；保留失敗，尚未放行 CUDA。

**v0.1.26** [K06 短例自動驗收](docs/tiny-cpu.md#v0126-k06-短例驅動)：Rust 預檢固定 schema 2，開發工具串接雙跑驗檔、合成、離線重建與 31 個 CPU 短例。

**v0.1.25** [雙環境長序列重建](docs/tiny-cpu.md#v0125-y12-長序列重建)：4,096＋128 通過，原生 2052、2053 仍有差異。

**v0.1.24** [離線重建參考環境](docs/tiny-cpu.md#v0124-y12-離線重建)：兩個新環境各 31 份短例與先前封存結果一致。Python 僅用於驗證。

**v0.1.23** 新增 [P1 合成參考檢查](docs/tiny-cpu.md#v0123-p1-合成參考)，重建 52 列及六種首差負例。只供測試，不改正式推論路徑。

**v0.1.22** [雙來源選擇與切換](docs/tiny-cpu.md#v0122-s08-01-雙來源切換)：可攜版請保留 `layerferry.exe` 原名；改名後請用 `--model-dir` 明確指定來源。

**v0.1.21** [Windows x64 CPU 可攜 ZIP](docs/tiny-cpu.md#v0121-windows-cpu-可攜版)可在解壓後執行。模型另外提供；可用 `--model-dir` 指向固定三檔所在目錄。

**v0.1.20** [驗檔取消與資源釋放](docs/tiny-cpu.md#v0120-k04-內部取消)：區分尚未開始、執行中和結案時取消，正式 CLI 已實測中斷後重新驗檔。

**v0.1.19** [驗檔監督與逾時](docs/tiny-cpu.md#v0119-k04-外部逾時)已用獨立程序實測。超時或退出不明時停止後續驗收。

**v0.1.18** 增加 [T00 中斷與撤銷檢查](docs/tiny-cpu.md#v0118-k02-中斷與撤銷)。寫入未完成不放行，已撤銷的驗檔結果即使還原也不能沿用。

**v0.1.17** 修正 [Windows 驗檔監看與雙跑核對](docs/tiny-cpu.md#v0117-t00-監看與-cpu-缺口)。驗檔、數值對照和 CPU 整體放行分開判定。

**v0.1.16** 完成 [LM Head 全詞彙驗證](docs/tiny-cpu.md#v0116-y07-lm-head)。正式 CPU 執行檔逐一比對四個前綴的 248,320 個分數；測試圖另驗雙停止 ID、同分、錯列和回滾。

**v0.1.15** 完成 [RAM PLE 逐站對照](docs/tiny-cpu.md#v0115-y07-ple)。合法 0、分隔符號、查表頭序與跨段卷積歷史均納入測試，表長異常或非有限結果會中止當次提交。

**v0.1.14** 完成 [Tiny MoE 路由與專家逐站驗證](docs/tiny-cpu.md#v0114-y07-moe)。合成測例涵蓋八層各 32 個路由專家，並在共享閘門運算前攔截溢位。

**v0.1.13** 加入 [HC 四路混合與殘差注入驗證](docs/tiny-cpu.md#v0113-y07-hc)。17 站共 153 組輸入通過，投影溢位會在閘門運算前回報錯誤。

**v0.1.12** 修正 [QSA 正負零的同分排序](docs/tiny-cpu.md#v0112-qsa-同分選列)。另以原生 top-k 只調整分界同分的對照，定位七例長序列差異；未修改的原生結果仍分開列報。

**v0.1.11** 補上 [Embedding 與 RMSNorm 的獨立對照](docs/tiny-cpu.md#v0111-y07-embedding-與-rmsnorm)。固定四個 ID 經過 34 個正規化站點，單站和串接的 450 次呼叫都在允差內。修正兩個人工故障揭露的問題：嵌入表殘缺時不再越界，平方和溢位時不再把錯誤當成零向量繼續推論。

**v0.1.10** 加入 [GDN 逐站與分段驗證](docs/tiny-cpu.md#v0110-y07-gdn)。六層各用上游與合成輸入驗 39 列，單站、整段和分段各 468/468；整段與分段的 22 個欄位逐位元相同。Rust 會拒絕破損歷史、無效衰減與正規化溢位。這是 Tiny CPU 的一項驗收，不代表原生長序列選列差異已消失。

**v0.1.9** 完成 [RoPE 與 QSA 的 CPU 分站驗證](docs/tiny-cpu.md#v019-y07-rope-與-qsa)。修正選擇器可能讀到可見前綴以外的組，並在合併前檢查尾鍵位置，拒絕非有限的索引與壓縮鍵。第 3、7 層的單站與串接各 92/92；原生整圖仍在 2,052、2,053 列出現差異。

**v0.1.8** 加入[分段與冷重算驗證](docs/tiny-cpu.md#v018-y03-分段與冷重算)。CPU 執行器在每個分段開始、提交前核對游標和快取結構。固定長序列在兩種切法下的 139 個共同位置全部一致（穩定組）。原生上游自己在第 2,052 列出現同分選區差異，該組不作 Y03 參考。

**v0.1.7** 新增 [Z06 串流核對與留存](docs/tiny-cpu.md#v017-z06-串流核對與留存)。逐票檢查整段有效快取，找出並修正第 2,188 個 token 的 MoE 路由錯選。固定 4,096＋128 重放的穩定組通過 135 個主序列邊界與 4 個探針；原生組在 2,052 的 QSA 選列仍有差異。正式 CLI 用修正後的 FP32 路由，狀態串流只在測試版啟用。

**v0.1.6** 新增 [Z05 CPU 雙端派送](docs/tiny-cpu.md#v016-z05-cpu-雙端派送)。測試版將八位專家分到兩個 CPU 執行緒，實際算完再依原順序合併。39 列整圖與單端結果相同，漏槽會回滾。正式 CLI 仍是單端 FP32，未啟用 GPU。

**v0.1.5** 修正 MoE 路由機率過早捨入成同分的情況。[Q8_0 混合長例](docs/tiny-cpu.md#v015-y11-長序列與路由) 已逐步對照 4,096＋128 的固定續段和自由生成。穩定選列 261/261、原生 256/261；只在測試版使用量化權重。

**v0.1.4** 新增 [Y11 混合精度測試](docs/tiny-cpu.md#v014-y11-混合精度測試)。八層路由專家 down 使用 Q8_0 儲存，按專家解碼後以 FP32 計算。只在測試版啟用，不是正式 GGUF 或 GPU 支援。

**v0.1.3** 依序保存 QSA 未滿四列的原始索引鍵與絕對位置，新增 [GDN 與 QSA 狀態核對](docs/tiny-cpu.md#v013-gdn-與-qsa-狀態核對)。

**v0.1.2** 新增 [Tiny 短序列全列診斷](docs/tiny-cpu.md#v012-全列診斷)，對照不同分塊的八層中間值與全詞表分數。

**v0.1.1** 增加 [CPU 重放與停止測試](docs/tiny-cpu.md#v011-重放與停止測試)，只編入 Rust 單元測試。一般推論介面不變。

測試工具另提供 [MoE 單算子重放](docs/tiny-cpu.md#moe-單算子重放)，用 NumPy 和原始權重獨立驗證專家路由與合併輸出。

[PLE 與四路 HC 檢查](docs/tiny-cpu.md#ple-與四路-hc-檢查) 可用固定 Tiny 三檔核對查表、卷積歷史、殘差注入與輸出混合。僅測試版本收集中間值。

## 跑第一個例子

使用 Windows x64、Rust 1.99.1、MSVC x64 工具與 Windows SDK。在專案根目錄開啟 PowerShell。前兩行準備固定版本的模型和套件，需要網路。建置完成後，推論可離線執行，無須 Python 或 GPU。

```powershell
.\tools\fetch-tiny.ps1
cargo fetch --locked --target x86_64-pc-windows-msvc
cargo build --release --frozen --no-default-features --bin layerferry
$exe = ".\target\cpu\x86_64-pc-windows-msvc\release\layerferry.exe"
& $exe tiny infer --ids "42" --max-new-tokens 8
```

輸出是 JSON。上例的 `generated_ids` 為 `[14510, 147909, 106987, 195814, 183478, 130744, 195814, 216620]`。用 `--max-new-tokens 0` 只觀察下一個 token，`--trace` 可檢查末列的 PLE 查表位置與每層入選專家。

詳見 [Tiny CPU 使用與驗證](docs/tiny-cpu.md)，含 Rust API、外部模型路徑、測試命令、4,096＋128 生成與兩組參考的差異。驗檔會獨立重建 [398 筆張量清單](docs/tiny-qwen4-tensors.csv)與[模型識別碼](docs/design/02-gguf.md#t00-識別碼對照)。

## 後續目標

[開工計畫](docs/start-plan.md)與 [Tiny 驗收矩陣](docs/design/08-verification.md#y14-必要驗收矩陣)列出尚待驗證的 CPU 算子、量化過渡、CUDA 和分配方式。正式模型先以雙 RTX 2080 Ti 22 GiB 與 Qwen4-35B-A3B UD-Q8_K_XL GGUF 為目標，再逐版加入 Q6、Q4、Q5。這一版尚未提供文字分詞、GGUF 載入、GPU 或硬碟查表。

## 技術範圍

- 單一 Cargo 套件，Rust Edition 2024。T00 驗 Tiny 三檔，T01 建立隔離的 Python 參考，T02 驗 Rust CPU。Python 僅用於測試。
- 預計 T03 起，在同一專案加入 `cuda` 功能，由 Rust 經 cudarc 呼叫 CUDA Driver API、cuBLAS 及預編譯的 `sm_75` 專用核心。詳見[建置與執行條件](docs/design/07-runtime.md#rust-與-cuda-建置)。
- 輸入規劃限於 Tiny Qwen4 原始 Safetensors 測試組及明確登錄的 Qwen4-35B-A3B 雙片 GGUF。Strata、llama.cpp 和 GGML 保留為研究資料，產品無需安裝這些引擎。

## 專案目錄與模型庫

**`models/` 在專案最外層**，與 `src/`、`tests/` 和 `docs/` 並列。下載工具只準備 Tiny 三檔。推論可用 `--models-root` 指定其他磁碟上的絕對路徑。權重與本機工具不隨 Git 分送。

| 位置 | 用途 |
| --- | --- |
| `models/Tiny-Qwen4/` | 目前讀取 `config.json`、`generation_config.json`、`model.safetensors`，只供測試 |
| `models/Qwen4-35B-A3B/UD-Q8_K_XL/` | 規劃中的第一個正式基準。Q6、Q4、Q5 各發行版本另設同層目錄 |
| `models/Qwen4-35B-A3B/shared/` | 規劃中的共用目錄。各版本只可共用已核對摘要和格式的 n-gram 第二片 |
| `src/model/`、`src/qwen4/` | Rust 的模型檢查和 Qwen4 計算圖，與權重分開 |

後續規劃讓模型庫可列出多個版本，每次只載入指定的一組。換版時重新驗來源和容量，並建立新的序列與快取。詳見[專案目錄與八章分工](docs/architecture.md#專案目錄與模型管理)、[版本選取規則](docs/design/02-gguf.md#s02-模型目錄與版本選取)及[分批開工計畫](docs/start-plan.md#建立目錄與模型庫的順序)。

規劃中的目錄列舉只讀檔案資訊。單一正式版本可另做[雙片完整驗證](docs/design/02-gguf.md#k11-正式雙片的離線驗證)，[多版盤點](docs/design/03-placement.md#k15-庫內檔長與共用資格)只讀明列的版本。離線分配試算使用[目標建置的快照](docs/design/03-placement.md#k12-離線快照與規劃交接)，搬到其他磁碟後需[重驗受影響的讀取路徑](docs/design/07-runtime.md#k17-換位置後的續跑判定)。這些操作尚未提供。

## 哪些量化版本列入計畫

本機 Q8 之外，規劃八組原始雙片。依[量化支援設計](docs/architecture.md#qwen4-moe-量化支援)驗證每個張量，同一個檔案內的 gate、up、down 可能各用不同編碼。檔名的位數不能直接決定解碼器或顯存需求。

| 發行版本 | 第二片 n-gram 表 | 每個 token 查 16 列的資料量 |
| --- | --- | ---: |
| 本機 UD-Q8_K_XL、UD-Q6_K_XL、UD-Q6_K | Q8_0 | 2,176 bytes |
| UD-Q4_K_XL、UD-Q4_K_M、UD-Q4_K_S | IQ4_NL | 1,152 bytes |
| UD-Q5_K_M、UD-Q5_K_XL、UD-Q5_K_S | Q5_1 | 1,536 bytes |

[開工順序](docs/start-plan.md#各量化版本的開工順序)列出每批要補的解碼、磁碟與雙卡測例。[分片與容量表](docs/qwen4-quantizations.csv)記錄發行清單和目錄試算。[詞表、模板及架構參數](docs/design/02-gguf.md#固定輸入識別的重算方式)已與本機 Q8 核對相符。八組尚未完成本機整檔驗證或推論測試。

## 運行時權重怎麼分配

先看[模型分配設計與資料流](docs/design/06-model-placement.md)或直接查[912 個張量的分配表](docs/q8-placement.csv)。以下是 Qwen4 Q8 的首個雙卡候選。

| 位置 | 配置 |
| --- | --- |
| GPU A | 詞嵌入、第 0–19 層、所屬專家和 PLE 投影。原編碼權重約 18.086 GiB |
| GPU B | 第 20–39 層、所屬專家和輸出頭。原編碼權重約 18.051 GiB |
| RAM／CPU | 只快取近期查到的 n-gram 列並中轉資料。顯存不足時可接手部分專家或舊 KV 頁 |
| 硬碟 | 20.266 GiB 的 PLE n-gram 大表留在 GGUF 第二片。每個 token 查 16 列，缺少的列按需讀取 |

上述正式版本都有 40 個主層，每層從 256 位路由專家選 8 位，另有一個共享分支。Tiny 有 8 層，每層從 32 位選 8 位。上表顯存只計本機 Q8 主幹權重，尚須預留狀態、工作區與傳輸緩衝。

## 研究結果

2026-12-18 本機 Strata 的啟動紀錄顯示兩卡分別負責 21 和 19 層。依本機 Q8 模型目錄試算，若保留完整主網路、1M 位置的 INT8 KV、索引和循環矩陣，單序列約需 47.76 GiB，已超過雙卡容量。先測 20+20 與 21+19，再評估把部分 KV 或冷專家移到主機。實際效能、顯存峰值與長文品質仍待驗證。

[Strata v0.2.35 原始碼對照](docs/strata-audit.md)涵蓋 64 組模組，列出可沿用的設計、缺口及驗收依據。首輪優先查證實際載入的 CUDA 核心、磁碟查表是否仍建立整表副本，以及轉換精度、暫存和輸出列造成的顯存峰值。

2026-12-20 用本機 llama.cpp b11941 指定原始兩片，可讀到 912 個張量的目錄，但[建立詞表時無法辨識 `qwen4`](docs/design/02-gguf.md#本機-b11941-詞表探測)。這是外部版本的歷史紀錄。正式驗收由 [Rust 載入器](docs/design/02-gguf.md#5-rust-詞表分詞與模板)獨立查驗詞表、原文輸入及推論。

## 詳細設計

先讀[架構與驗收計畫](docs/architecture.md)，或查[二十項跨章設計](docs/architecture.md#跨章設計索引)、[十五項複查決策](docs/architecture.md#十五項複查決策)及[X01–X14 跨章補充](docs/architecture.md#十四項跨章補充)。另見 [Z01–Z12 開工前核對](docs/architecture.md#開工前十二項核對)。本次目錄、版本與資源生命週期的規則集中在 [K01–K20](docs/architecture.md#模型庫與開工前二十項核對)。這些索引沿用八章的 53 組驗收案例。

[雙卡基準](docs/design/01-modules.md#f05-雙卡基準與通過條件)以 4,096 個輸入、最多 128 個輸出分開檢查提早停止、固定重放與真實生成。滿長驗收要求[預先選定的自然提示](docs/design/01-modules.md#n02-自然輸入與滿長驗收)至少一例生成滿 128 個。先用[合成小模型](docs/p1-reference.csv)比對基本計算，再以[真實權重的算子參考](docs/design/08-verification.md#f08-真實權重的算子參考)核對實際 Q8 分片。

| 設計 | 要解決的問題 |
| --- | --- |
| [01 專案結構與模組介面](docs/design/01-modules.md) | 專案如何分目錄，Rust 和 CUDA 如何交接資料，誰負責執行、取消和回收？ |
| [02 Qwen4 MoE 權重載入與文字輸入](docs/design/02-gguf.md) | 如何定位一個版本，驗證 Tiny 三檔、各版 GGUF 兩片、張量形狀、詞表和分詞？ |
| [03 記憶體預算與自動配置](docs/design/03-placement.md) | 如何決定雙卡切點、各卡專家數和主機需求，空間不足時如何回報？ |
| [04 CPU／GPU 專家調度](docs/design/04-experts.md) | 如何解碼混合投影、分派每層選出的專家、合併加權結果並量測等待？ |
| [05 KV Cache 與長上下文](docs/design/05-context.md) | 如何分頁、取回遠端歷史，並在取消或編輯時還原完整狀態？ |
| [06 MoE 模型分配與硬碟查表](docs/design/06-model-placement.md) | 每個權重放在哪裡，何時從磁碟讀取，顯存或 RAM 不足時調整哪些項目？ |
| [07 啟動、資源調度與故障恢復](docs/design/07-runtime.md) | 怎麼確認實際執行版本與安全換版、協調預取與必要傳輸，取消或故障時如何回收？ |
| [08 數值參考、效能證據與退出條件](docs/design/08-verification.md) | 如何找出第一個計算錯誤，公平比較速度與判定長文是否可用？ |

## 研究與資料

| 文件 | 用途 |
| --- | --- |
| [逐模組對照](docs/strata-audit.md)和[分組清單](docs/strata-modules.csv) | Strata 來源、模組責任、設計取捨、驗收編號及重算方式 |
| [引擎與論文比較](docs/research.md) | Strata、llama.cpp 及其他系統的適用條件與七組實驗 |
| [本機 Q8 調查](docs/qwen4-workstation.md) | 分片辨識、裝置限制與容量計算方法 |
| [逐層權重](docs/q8-layers.csv) 和 [雙卡切分試算](docs/q8-splits.csv) | 可重算的位元組資料與 390 組靜態容量估算 |
| [布局敏感度](docs/q8-layout-sensitivity.csv) | 每卡可用 20 GiB 時，原始精度與 BF16 展開為 FP32 的 20 組比較，含 20+20 與 21+19 的逐卡餘額 |