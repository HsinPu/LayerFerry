# Qwen4 Q8 在雙 RTX 2080 Ti 上的容量與執行路徑

2026-12-18，Windows 10 Pro。這是唯讀調查與容量試算。2026-12-20 補查模型所在磁碟、逐張量分配、PLE 列讀取與[三位專家的權重區間](design/06-model-placement.md)。未切換正在服務的模型、傳送生成請求、變更驅動或測量吞吐量。

**先以 4K、32K、128K 測連續分層，對照 20+20 與 21+19。** 512K 起要特別檢查工作區。若 1M 保留全部 Q8 主網路、INT8 KV、索引與 FP32 循環矩陣，單序列約 47.76 GiB，已超過兩卡合計的 44 GiB。建議優先實驗 KV 分層，再考慮移出更多專家。

## 1. 本機看到什麼

| 證據 | 結果 | 能判斷的範圍 |
| --- | --- | --- |
| NVIDIA 裝置查詢 | 兩張 RTX 2080 Ti，各 22,528 MiB，SM 7.5，各自回報最高 PCIe Gen3 ×16 | 上限，尚未測得有效頻寬、併發爭用與尾延遲 |
| CUDA Driver API | `cuDeviceCanAccessPeer` 在 0→1、1→0 都成功回傳，能力值皆為 0 | 本次驅動環境不可直接存取對方顯存。未據此判定實體連線原因 |
| Windows 拓撲 | Xeon E5-2697 v4，2 個封裝、36 個實體核心、72 個邏輯處理器，RAM 127.88 GiB | 兩個處理器群組分別為 64、8。兩個封裝分別為 36、36，第二顆橫跨群組 |
| Strata 啟動檔、執行設定 | Terminal v0.2.28，Q8 GGUF、INT8 KV、32,768 個常駐 KV 位置、prefill 4096 | 是設定資料。磁碟上的 `gpu` 值為 0，單看這個值會誤判實際分工 |
| 本機 8082 的 `/health`、`/v1/status` | Qwen4-35B-A3B UD-Q8_K_XL 已載入，引擎 0.1.79，最大長度 1,048,576，請求與服務槽數均為 1 | 證實此服務的配置。尚未驗證 1M 長文品質或多請求能力上限 |
| `/v1/telemetry` | `resolved=true`，來源 `engine_start_log`，自動切成 GPU 0 第 0–20 層、GPU 1 第 21–39 層 | 啟動時的分配。每卡執行時間、重疊率、命中率仍需追蹤 |
| 本機 llama-server | Windows CUDA 12.4 目錄，`--version` 為 b11941、19ff817fb | 服務端僅查版本與說明。12 月 20 日另用同版 DLL 指定兩片，[詞表探測](design/02-gguf.md#本機-b11941-詞表探測)失敗，未執行推論 |

使用 [CUDA 同儕存取查詢](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html) 與 [Strata 遙測欄位定義](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/TERMINAL_TELEMETRY_FIELDS.md) 解讀結果。當時兩張卡都已有大量顯存占用，以下不假設能與現有服務並行再載入一份模型。

**版本邊界。** 表中服務、參數及遙測屬於 12 月 18 日的紀錄。另查的 [v0.2.35 原始碼](strata-audit.md)用於找出需要補量的成本。例如分段時 [Main 對應最後一張卡](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/gpu_roles.py#L1-L12)，角色和卡號要分開。此規則不改寫舊的 21+19 觀測，也無法證明已安裝的引擎採用新版行為。

### Windows 對設計的直接影響

- **跨卡**。先用固定頁主記憶體的雙緩衝，分開量 D2H、H2D 與整段等待。每個緩衝區須等最後一位讀取者完成才可覆寫。固定頁額度設上限，記錄分配失敗與降級。[CUDA 多卡指南](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) 和 [傳輸最佳實務](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-c-best-practices-guide/index.html)
- **CPU**。先以實體核心做基線，再加入超執行緒。用 Windows 的核心、封裝、NUMA 與群組關係建表。以跨群組執行緒池測單封裝、雙封裝及資料本地性。記憶體初次觸碰後再測，分配偏好不保證實際所在節點。[處理器群組](https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups)、[拓撲查詢](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex)、[NUMA 分配](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualallocexnuma)
- **顯存**。逐卡比較 CUDA 可用量、應用程式的 DXGI 預算餘額與使用者限制，扣除尚未分配的成本。記錄採樣時間，避免重複扣除已載入權重。Windows 的預算會隨桌面負載改變。[DXGI 預算說明](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info)
- **精度**。檔案中有 BF16 張量，SM 7.5 的首個候選路徑為載入時轉 FP16 或 FP32，再用 FP32 參考核對。逐類測溢位、精度及轉換暫存。不可假設所有 Q8_0 算子都能直接受益於 INT8 Tensor Core。[Turing 調校指南](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)

## 2. 先辨識模型檔案角色

Qwen 官方的 [模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 與 [原始設定](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 顯示，40 層主網路重複十組「三層 Gated DeltaNet、一層 Qwen Sparse Attention」。每層有 256 個路由專家，每個 token 選 8 個，另有 1 個共享專家。隱藏寬度 2,048，門控殘差有 4 路。模型還有 n-gram 查表與一層 MTP，僅用 35B × 每參數 1 byte 會漏算。

| 本機檔案 | 整檔 bytes | 實際讀到的 GGUF v3 資訊 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | 911 張量，41 層，含 1 層 NextN。第 40 層占 30 張量、1,718,373,376 bytes |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` | 21,760,487,616 | 只有 `per_layer_token_embd.weight`，形狀 128 × 160,003,584，型別 Q8_0 |
| `trunk40-UD-Q8_K_XL.gguf` | 38,811,802,752 | 40 層、1,021 張量。Q8_0 344 個、BF16 352 個、FP32 324 個、FP16 1 個 |

第一片的 `split.no=0`，第二片為 1，兩者均宣告 2 片、912 張量。第二片的 Q6 **檔名符合這版 Strata 的共用 PLE 規則**。本次以唯讀方式計算兩片完整 SHA-256，與 [v0.2.28 固定檔案表](https://github.com/Niko1221/Strata/blob/v0.2.28/terminal/strata_control/qwen4_family.py) 相符。該表指定的 Unsloth 版本為 `85a51187d937d87d799be9a10fa30732ee31432c`。

| 完整檔案 | 本機 SHA-256 |
| --- | --- |
| Q8 第一片 | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| PLE 第二片 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| 本機產生的 trunk | `bfa3e92049721f81b4f7d9da30bfaee3b4c9b034591d185e11c96700a315929f` |
| 本機 mtp-rt/dense.bin | `8df884ef39ea5f505befd10c11faf4064c0e9a4a81e84045b5ade6c6a94b520c` |
| 本機 mtp-rt/experts.bin | `463514175ab068f3302d598e6048498c46d4a5fe3dbcd8521175a2f014df2dc0` |

後三列是本機衍生檔案的識別值，未與上游原始權重直接比對。磁碟設定同時出現 `--spec 2` 與 `qwen4_mtp_spec=3`。實驗要記錄最終引擎參數、實際草稿與接受數，不能只從檔案存在推斷已啟用哪個草稿或深度。

調查日 [Unsloth Q8 第二片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf) 的完整雜湊與本機共用表相同。[上游 Q8 第一片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf) 當時則為 `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8`。[上游更新紀錄](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commits/main) 和 [Strata 的版本核對](https://github.com/Niko1221/Strata/issues/8721) 記載 12 月 7 日的 MTP 變更。未下載新 Q8 逐張量比對，不能斷言兩版的所有差異都在草稿層。效能報告須另記實際使用的草稿權重指紋。

原始分片與處理後的 trunk 是兩條載入路徑，不能同時加進模型權重。Strata 的[轉換工具](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/qwen4_split_gguf.py) 拆開合併張量並取出主網路。本機原始第一片扣掉 MTP 後的資料長度，正好等於 trunk 的 38,800,790,016 bytes。長度相等還需逐段驗證內容與順序。另有 pack、MTP 執行檔案和視覺投影，未列入文字基線。

### 檢查方法與重現資料

依 [GGUF 規格](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) 讀標頭、鍵值、張量目錄與對齊，未展開權重。按 offset 排序，以相鄰差值或檔案終點取得區段長度，逐張量比對形狀和 [GGML 型別](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) 的編碼長度。這三份檔案各區段皆剛好吻合。一般檔案須另處理對齊填充。[Q8_0 區塊](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) 每 32 值為 32 bytes 加 2 bytes 尺度。

下表 SHA-256 只覆蓋檔案開始至張量資料起點之前的 bytes，包含對齊區。可用來辨認這次讀到的目錄版本，無法檢出權重內容損毀。

| 範圍 | bytes | 目錄 SHA-256 |
| --- | ---: | --- |
| Q8 第一片 | 11,006,560 | `ccf5b8d51aaa568b3fb3248676248a398fd844bc0f62221ad5789afefeaabe2f` |
| PLE 第二片 | 192 | `226b6ae0b9780925b83ab05b8cf5c8c0904d294226e58f426f529549d3bcd0fb` |
| trunk | 11,012,736 | `2837440acfc063bd8b16b8e1e1df2680d274910c6485beaa06f94e67c998139c` |

## 3. 容量試算

[逐層資料表](q8-layers.csv) 中，`scope` 是從 0 開始的層號或輸入、輸出部分。只把名稱含 `_exps.` 的三組權重計入路由專家，共 120 個張量。其餘包含共享專家、路由、注意力、卷積、殘差與投影。

| 項目 | 數量或容量 | 設計意義 |
| --- | ---: | --- |
| 一組路由專家 | 3,342,336 bytes，3.1875 MiB | 三個 2048 × 512 的 Q8_0 矩陣，方向依投影而定 |
| 全部 40 × 256 組 | 31.875 GiB | 每層 816 MiB，約占主網路 88.2% |
| 其他主網路權重 | 4.261 GiB | 包含 token embedding、輸出頭與第 1 層的 PLE 投影 |
| 主網路合計 | 36.136 GiB | 採原編碼保存，不含 PLE 大表、MTP 或中間緩衝 |
| PLE 大表 | 20.266 GiB | 留在原始第二片，按需查列。16 次 128 維 Q8_0 列查找的有效資料共 2,176 bytes/token，實際區塊讀取可能更多 |

### 2026-12-20 補查磁碟路徑

原始檔在 C 槽 NVMe 上，NTFS，邏輯磁區 512 bytes，實體磁區 4,096 bytes。以 4 KiB 直接讀取核對一般讀取，共 36 列一致，含跨區塊和最後合法列。兩組 16 頭測例分別要求 65,536 與 69,632 bytes。重現條件及摘要見[硬碟查表設計](design/06-model-placement.md)。未核實當前 Strata 服務的實際 I/O 模式。

[912 個張量的分配表](q8-placement.csv)以這組檔案的絕對位移為準，列出 20+20、21+19 和 25% 專家在 CPU 的候選。下方 390 組歷史試算保留原有公式，未加入新設計的暫存區。

### 逐卡靜態容量公式

採 [Strata v0.2.28 容量估算](https://github.com/Niko1221/Strata/blob/v0.2.28/terminal/strata_control/qwen4_fit.py) 的 INT8 KV、索引與 GDN 矩陣係數，配合 LayerFerry 假設的**每張卡只保存所屬層**。此試算未反推 Strata 執行時的配置。

令 T 是已存 token 數，R 是 GPU 上的 KV 位置數。每卡有 A 層 QSA、G 層 GDN，W 是該卡的權重 bytes。完整常駐時 R = T，分層時 R = min(T, 32768)。

```text
每卡靜態 bytes = W + A × (1056 × R + 128 × T) + G × 2,097,152
兩卡外移 KV bytes = (T − R) × 10,560
每張卡餘額 = 22 × 2^30 − 每卡靜態 bytes
```

10 層 QSA 的 INT8 KV 每位置共 10,560 bytes，索引另計 1,280 bytes。30 層 GDN 各 32 × 128 × 128 個 FP32 數值，共 60 MiB。短卷積歷史、索引額外結構、工作區、頁面對齊、桌面、驅動、重排、跨卡緩衝、檢查點與 MTP **尚未扣除**。其他引擎的 INT8 格式可能有不同開銷。

### 兩卡各 20 層的結果

以下單位均為 GiB。首卡持輸入 embedding，末卡持輸出頭。外移欄只列額外 KV，RAM 還要按實際模式另計 PLE 列快取或完整副本、CPU 權重、映射和主機緩衝。

| 已存位置 | GPU 常駐 KV | GPU 0 | GPU 1 | 兩卡合計 | 外移 KV | 較緊張那張卡的餘額 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 4K | 18.137 | 18.102 | 36.240 | 0 | 3.863 |
| 32K | 32K | 18.296 | 18.260 | 36.556 | 0 | 3.704 |
| 128K | 128K | 18.837 | 18.802 | 37.640 | 0 | 3.163 |
| 256K | 256K | 19.560 | 19.525 | 39.085 | 0 | 2.440 |
| 512K | 512K | 21.005 | 20.970 | 41.976 | 0 | 0.995 |
| 1M | 1M | 23.896 | 23.861 | 47.757 | 0 | −1.896 |
| 1M | 32K | 18.901 | 18.866 | 37.767 | 9.990 | 3.099 |

完整的 [390 組容量試算](q8-splits.csv) 枚舉 1 到 39 的所有切點。每列 `first_layer_gpu1=K` 代表 GPU 0 接第 0 至 K−1 層，GPU 1 接第 K 至 39 層。`all` 與 `kv32k` 分別為完整常駐及最多 32K KV 常駐。`smaller_headroom_bytes` 為逐卡餘額的較小者。四捨五入僅用於顯示。

在等容量、無額外開銷的假設下，10 組配置都由 K=20 留出最多的最小餘額。Strata 的 K=21 給末卡保留更多空間，應在加入輸出、草稿和工作區之後重新比較。**容量最均衡的切點未必最快**。1M 外移約 9.99 GiB 是儲存量，單步傳輸量取決於實際讀到哪些 KV 頁。

例如額外預留每卡 2 GiB 時，128K 完整 KV 有 K=19、20、21 三個切點通過靜態檢查，256K 只剩 K=20，512K 與 1M 均無切點通過。1M 改成 32K 常駐 KV 則又有 K=19、20、21 可測。2 GiB 只是敏感度分析的假設，實際預留量需逐卡量測，不能據此保證載入成功。

### 同一個 1M 配置的成本差異

以下沿用 [20+20 的受控試算](design/06-model-placement.md)，每卡假設有 20 GiB 可分配，使用原編碼主網路、32K GPU KV、1M 容量、索引、卷積及 PLE 列緩衝。採這套假設時不能直接使用上方 22 GiB 的靜態餘額。每列只改一個條件，單位為 bytes。

| 假設 | A 餘額 | B 餘額 | 還要查證的條件 |
| --- | ---: | ---: | --- |
| 基準，主機只存舊 KV | 1,172,983,532 | 1,216,204,524 | 另有 10,726,932,480 主機 KV。主機若改保留完整鏡像則為 11,072,962,560，再計配置填充與固定頁限制 |
| 兩卡各額外保留一層完整 KV 暫存 | 65,687,276 | 108,908,268 | 每卡扣除 1,107,296,256。若改成借用專家區，必須核對實際移出哪些權重 |
| 只把全部 BF16 權重改以 FP32 常駐 | −454,930,708 | −369,766,676 | 已釋放原副本也超支。應先驗證算子及實際常駐精度 |

[逐算子成本](design/03-placement.md)與[主機副本和前綴傳輸](design/05-context.md)列出重算方法。其他長度與切點見[布局敏感度表](q8-layout-sensitivity.csv)。這是由原始碼提出的壓力情境，不能當成本機實測。歷史 CSV 保留原公式。

## 4. 哪些成本值得先量

1. **分層交接**。假設傳完整四路 FP16 殘差，每 token 為 4 × 2,048 × 2 = 16 KiB，4096 token 為 64 MiB。經主機中轉有兩段複製。比較 256、512、1024、2048、4096 的分塊，報實際資料型別、位元組及等待。
2. **專家搬運**。若每一步 40 層選出的 320 個專家都要上傳，僅路由專家權重就有 1,020 MiB/token。這是極端情境的算例。若都常駐則權重上傳可為零。CPU 計算若每層按目的地合併，單一 CPU 工作池收發一對 2,048 維 FP16 向量的有效資料僅 8 KiB/層，另計路由、同步、型別轉換與 CPU 計算。
3. **熱度資料**。本機 `expert-profile-40x256.bin` 為 81,944 bytes。檢查 STRP v1 標頭、全部 10,240 對與反向索引，均符合 `slot = expert_id × 40 + layer_id`。這是[均勻初始化](https://github.com/Niko1221/Strata/blob/v0.2.28/terminal/strata_control/qwen4_family.py)，不能當作觀測頻率。執行期是否另行調整仍待量測。若專家全常駐，熱度替換也沒有容量收益。
4. **狀態恢復**。除 KV 外還要核對 QSA 索引、GDN 循環矩陣與卷積、PLE 的 n-gram 與卷積歷史。測試分塊與整段等價，尤其 `blk.1` 的 PLE、QSA 的 2048 前後、頁面邊界及取消後重用。

下一步與失敗判準見[研究比較與實驗矩陣](research.md)。
