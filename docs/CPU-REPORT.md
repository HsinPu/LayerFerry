> 歷史記錄：本文件保存先前 OLMoE／Qwen3／CPU 的設計或交付證據。第一版目前僅支援 Qwen3.8-Flash-Next；舊模型與 CPU hybrid 未啟用。現行範圍見 [README](../README.md) 與 [第一版驗收](FLASH-NEXT-V1.md)。

# LayerFerry CPU／GPU 混合推理實測

日期：2026-10-07。這份報告記錄本機 OLMoE Q4_K_M 的 CPU expert 實作與驗證，原始 JSON、trace、API 證據保存在專案 `reports/`；執行產物不加入 Git。

## 結論與啟動

已交付有界 FP32 CPU reference、原生 Q4_K／Q6_K CPU expert、固定 CPU／GPU decode 分工、兩個 pinned result slots 與 CUDA events、取消／失敗清理、Monitor／About 和每請求指標。

本次短 decode 冷／熱快取測試選用 **native 8 workers、CPU 處理 75% 未命中專家、overlap 開啟、2 GiB GPU packed cache**。比例作用於每層未命中專家群組並向下取整，不代表 CPU 使用率，也不是把全部專家固定切成 75%／25%。GPU cache hits 仍由 GPU 處理。這是此工作負載的建議 profile，沒有證明適合所有模型與長上下文。

雙擊根目錄 `start_layerferry_cpu.bat`，約 34 秒載入後開啟 <http://127.0.0.1:8082/>。原本 `start_layerferry.bat` 與 `configs/default.yaml` 保留 GPU-only。

```powershell
Set-Location 'C:\Users\win10\Desktop\LayerFerry'
& .\.venv\Scripts\python.exe -m layerferry --config configs/hybrid-native.yaml serve
```

OpenAI base URL：`http://127.0.0.1:8082/v1`，model：`layerferry-olmoe`，API key 可填 SDK 佔位文字 `local`。一次執行一個請求，其餘有界排隊；本次沒有加入多 active requests、工具呼叫、思考、MTP 或 DFlash。

## 固定環境與數學模式

| 項目 | 實際內容 |
| --- | --- |
| CPU | 2 × Xeon E5-2697 v4；36 實體／72 邏輯核心，AVX2 |
| GPU | 本機 RTX 2080 Ti，回報 22,528 MiB VRAM |
| RAM | 127.90 GiB；Windows 10 Pro 19045 |
| Runtime | Python 3.12.10；Torch 2.6.0+cu124；gguf 0.19.0 |
| 模型 | bartowski/OLMoE-1B-7B-0924-Instruct-GGUF，Q4_K_M，4,213,513,024 bytes |
| 模型 revision | `7448e4317d367a3d6838fe367fe996758da6fc6e` |
| GGUF SHA256 | `3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe` |
| 模型結構 | 16 layers，64 experts／layer，top-8，hidden 2048，FF 1024 |
| Context／prefill chunk | 2048／128；模型原生 context 4096 |
| GPU 路徑 | packed 權重在有界工作區還原 FP16，原始路由權重與固定合併順序 |
| CPU native | Q4_K／Q6_K dot + Q8_K activation，FP32 中間／輸出，合併前轉 FP16 |
| CPU reference | 分塊反量化與 FP32 matmul；有界暫存，不保存完整 dense 模型 |
| 原生來源 | ggml／llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d`，9 份固定來源的 SHA256 鎖定 |
| 原生建置 | 專案內 Zig 0.14.1／Clang 19.1.7，C ABI DLL；ABI／來源 revision／DLL hash 驗證 |

CPU 原生路徑的 activation 量化會引入數值差異；不是無損運算。kernel 與同樣 Q8_K activation 的獨立 oracle 比較，再另測與 GPU FP16／FP32 reference 的差異。

## 效能量測方式

`benchmarks/hybrid_decode.py` 使用同一份已驗證模型，固定 35 prompt tokens、16 output IDs、15 次 decode forward；EOS 不提前結束。第一個輸出 ID 歸在 prefill，因此 decode t/s 分母是 **15 forward steps／decode seconds**。第一組 GPU greedy continuation 固定供後續 teacher forcing 使用，不把自由生成長度差異當成提速。

每 profile 三次，輪流正向／反向執行，runtime Torch threads 固定 8。效能量測不開 profiler；trace 另外執行。三個樣本的 median／線性插值 p95 只提供有限波動資訊，不能代表正式尾延遲 SLA。teacher forcing 固定 token 序列，仍可能因數值差異而改變路由，品質測試另記錄 routing drift。

冷快取：prefill 前和 decode 前清空 GPU expert cache，decode 後續可自行變熱。熱快取：每筆先以 GPU-only 對同 prompt／token IDs 生成種入快取，保留 546 resident experts，再測候選；種入時間不計入候選工作負載。Prefill 的冷 miss 不入 GPU cache，所以不能宣稱 prefill 自動替 decode 暖 cache。

### 冷快取：每 profile 三次

| Profile | Decode median t/s | 相對 GPU | Prefill median s | Total median s | Total p95 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpu | 0.7935 | +0.00% | 10.0119 | 29.2457 | 29.8133 |
| native8-sync | 0.9705 | +22.30% | 11.8484 | 27.3140 | 28.4332 |
| native8-overlap | 0.9821 | +23.77% | 9.9600 | 25.1348 | 25.2550 |
| native12-overlap | 0.9807 | +23.59% | 9.9557 | 25.1398 | 27.9769 |
| native16-overlap | 0.9845 | +24.07% | 9.9763 | 25.2481 | 25.2514 |
| native8-f25 | 0.8398 | +5.84% | 10.0181 | 27.8834 | 27.9462 |
| native8-f75 | 1.2268 | +54.61% | 10.0422 | 22.1901 | 25.1553 |
| native8-f100 | 3.4910 | +339.96% | 12.6926 | 17.0729 | 17.1519 |
| native8-cache0 | 3.4900 | +339.84% | 12.3001 | 16.5638 | 17.2542 |

### GPU-only 種入熱快取：每 profile 三次

| Profile | Decode median t/s | 相對 GPU | Prefill median s | Total median s | Total p95 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpu | 0.8509 | +0.00% | 8.3874 | 26.0441 | 26.1119 |
| native8-f75 | 0.9499 | +11.63% | 8.4308 | 24.2311 | 24.4122 |
| native8-f100 | 1.0015 | +17.70% | 8.4098 | 23.3974 | 23.4335 |

預先訂定的短 workload 效能門檻：decode median 至少提高 10%，首 token 工作的 prefill median 不退步超過 5%。raw benchmark 不含 HTTP／文字輸出排程，因此 prefill 是首 token 計算的 proxy；完整服務 TTFT 另由 API 驗證記錄。75% profile 在本次冷／熱測試均通過；100% 在冷測試 prefill 約退步 27%，未通過該門檻，保留作實驗對照。

冷測試 CPU 100% 與 cache=0 結果接近：所有 decode miss 都分配 CPU，沒有 GPU miss admission；attention、非專家層與 prefill 仍在 GPU。不要將這組叫作整模型 CPU-only。8／12／16 native workers 的 50% profile 吞吐相近，選 8 降低執行緒成本；這不是完整 CPU thread 曲線。

## 品質與路由驗證

正式小樣本涵蓋知識、算術、程式、摘要、行星五個 prompt；排除所有後端一致的 prefill 首位置，每 profile **35 個實際 CPU 受影響的 decode 位置**。門檻在比較前固定：平均 NLL 增量 ≤ 0.05 nats、平均 KL ≤ 0.01、top-1 agreement ≥ 95%、所有值有限。

| Profile | Mean NLL | ΔNLL nats | Mean KL | Top-1 | Route set 變更／560 | Ordered top-k 變更／560 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU baseline | 0.187443 | 0 | 0 | 35/35 | 0 | 0 |
| Native8 50% | 0.186682 | -0.000761 | 0.000210 | 35/35 | 22 | 86 |
| Native8 75% | 0.192357 | +0.004914 | 0.000450 | 34/35 | 21 | 86 |
| Native8 100% | 0.189520 | +0.002077 | 0.000492 | 34/35 | 33 | 123 |
| Native8 100%／cache0 | 同上 | 同上 | 同上 | 34/35 | 33 | 123 |

平均 expert membership change fraction：50% 為 0.004911，75% 為 0.004688，100% 為 0.007366。這些數字確認 teacher-forced 並未凍結路由；沒有把不同專家工作當成固定 routing 的計算比較。

75% 和 100% 的一個 top-1 差異發生在算術 prompt 的近並列候選。這是小樣本的 logits 接近與路由一致性檢查，未測完整任務 accuracy、長文章、中文能力、原始 BF16 checkpoint 或 Flash-Next，不能宣稱模型品質全面相同。

另外捕捉一個真實 GPU baseline decode 的 **全部 16 layers**，以相同 hidden、top-8 IDs 與原始 route weights 重播 reference／native／獨立 Q8_K oracle。shape／finite／路由未變／每層 relative L2 ≤ 5% 的預先門檻均通過。這組才固定 expert routing；不將它與真實模型 teacher-forced 測試混為一談。

16 層最大 relative L2：native／GPU **2.2218%**、reference／GPU **0.08026%**、native／reference **2.2227%**。經路由合併後，native／獨立 Q8_K oracle 最大 absolute error **0.00006103515625**、relative L2 **0.11060%**。這包含各後端／合併的浮點差異；與單 expert Q8_K oracle 測試的精度範圍分開。原始證據：`reports/cpu-fixed-routes.json`。

## 有界記憶體與生命週期

native B1 managed CPU workspace **48,560 bytes**；reference B1 **977,408 bytes**。兩個 result slots 加一個輸入 pinned buffer **24,576 bytes**，decode GPU hybrid arena／staging 合計 **57,344 bytes**。設定中的 64 MiB scratch、16 MiB pinned、64 MiB GPU workspace 是容量上限，不是全部預先配置，也不是程序 RAM 總量。

workspace 不含借用的 packed 權重／hidden、Python、allocator、BLAS 或 OS thread stacks；原始量化專家約 4 GB 常駐 RAM。RAM／VRAM planner 保留另外的 headroom。這次未將完整模型反量化或 repack 成第二份常駐 dense 權重。

| 快取條件／profile | Torch peak allocated bytes 範圍 | Torch peak reserved bytes 範圍 |
| --- | ---: | ---: |
| cold／gpu | 3,098,981,888–3,100,096,000 | 3,307,208,704–3,309,305,856 |
| cold／native8-sync | 2,992,775,680–2,993,431,040 | 3,181,379,584–3,181,379,584 |
| cold／native8-overlap | 2,993,316,352–2,993,431,040 | 3,181,379,584–3,181,379,584 |
| cold／native12-overlap | 2,993,316,352–2,993,431,040 | 3,181,379,584–3,181,379,584 |
| cold／native16-overlap | 2,992,775,680–2,993,431,040 | 3,181,379,584–3,307,208,704 |
| cold／native8-f25 | 3,094,307,328–3,094,848,000 | 3,307,208,704–3,307,208,704 |
| cold／native8-f75 | 2,503,434,752–2,503,975,424 | 2,657,091,584–3,307,208,704 |
| cold／native8-f100 | 1,003,997,184–1,004,111,872 | 1,166,016,512–2,634,022,912 |
| cold／native8-cache0 | 1,004,111,872–1,004,111,872 | 1,166,016,512–1,166,016,512 |
| seeded／gpu | 3,103,988,224–3,105,102,336 | 3,328,180,224–3,330,277,376 |
| seeded／native8-f75 | 3,104,032,256–3,104,032,256 | 3,328,180,224–3,330,277,376 |
| seeded／native8-f100 | 3,104,032,256–3,104,032,256 | 3,330,277,376–3,330,277,376 |

這是 Torch 程序的 allocated／reserved，不含其他程序與驅動；reserved 受前筆 allocator 狀態影響，不等於此 profile 必須使用的容量。GPU cache 為 lazy quota。native 8／12／16 workers managed B1 workspace 分別是 48,560／64,944／81,328 bytes。

外部 1 Hz 程序樹 RAM 觀測以 trace `baseTimeNanoseconds` 和 capture 起始 timestamp 對齊：profiler 前 559 個樣本 RSS 最大 **5,592,342,528 bytes（5.2083 GiB）**；整段 696 個樣本最大 **17,254,854,656 bytes（16.0698 GiB）**。Windows lifetime peak working set **17,302,134,784 bytes（16.1139 GiB）**。後兩者包含 profiler／大型 trace 處理與匯出，不能當一般推理用量；1 Hz sampling 也可能漏掉短峰值。沒有逐 profile RAM phase marker，所以不宣稱每 profile 精確 RAM peak。

GPU cache hits 在 miss 工作之前 reserve，避免本層後面的 miss 淘汰正在使用的 hit。CPU worker 只執行 CPU backend；CUDA、cache、路由合併由 owner lane 控制。一個 CPU future、兩個 pinned result slots，以 copy／consumer／merge events 控制重用。取消及失敗先 join／drain 再釋放 borrowed weights，避免上一請求污染下一個；device fatal error 將 ready 設為 false。

重新設定在 generation lock 下先建候選後退役原後端，失敗回復設定；運行中不修改 memory budgets，預算改動需要 unload／reload。載入、native setup 取消、future、CUDA event／drain 失敗及卸載清理都有回歸測試。真實 SSE 中斷後的下一請求另由 API 驗證。

## CPU／GPU 重疊的證據

Torch profiler trace 在本機此組 capture 中只有 host ranges，CUDA kernel rows 為 0；`reports/hybrid-device-trace.json` 明確記錄 proof incomplete。host GPU submission 並不能證明 device 正在計算。

另以已安裝的 Nsight Systems 2024.5.1 於 50%／8 workers／overlap 模式，載入與 prefill 後 capture 4 次 decode。`reports/nsys-workload.json` completed=true；成功 retry 的 profile／export／analyze 均 exit 0。

| 已記錄項目 | 實際結果 |
| --- | ---: |
| 完整 CPU expert NVTX ranges | 195，與 helper CPU completed count 195 相符 |
| 同程序 device CUDA kernels | 70,342 |
| 排除的 memcpy rows | 4,808 |
| CPU execute envelope union | 186.041646 ms |
| GPU compute kernel union | 1,508.440002 ms |
| CPU envelope／GPU kernel 交集 union | **2.130412 ms** |
| 已記錄 CPU／GPU 區間交集占比 | 1.1451%／0.14123% |

這證明存在 device 計算與 CPU expert execute envelope 的重疊，效果很小。CPU envelope 含驗證／native pool 等待，不等於每核心忙碌時間。Nsight 回報 driver 13.3 由 CUPTI 12.6 fallback，並警告可能未收集全部 CUDA／NVTX events；`trace_completeness_verified=false`。上述比例僅以已記錄區間計算，不能宣稱全量覆蓋或保證 overlap 提速。

首次 capture 因 helper 將 NVTX 負返回值錯判為未啟用而中止；修正後重跑，首次失敗檔保留。最終證據：`reports/hybrid-nsys-retry.nsys-rep`、`.sqlite`、`nsys-overlap.json`、`nsys-capture-summary.json`（含 warnings／檔案 SHA256）。分析器不以 host submission、CUDA runtime API、memcpy 代替 GPU compute kernel。

Monitor 的「非同步已啟用」表示排程模式，沒有把它當作每次請求已量測到重疊或保證提速。50% sync 與 overlap 的短測差異很小；本次 CPU 路徑避免部分 GPU miss 權重搬移／反量化工作；尚未分離量化算術、路由漂移與各階段成本對吞吐的影響，沒有以 trace 的被 instrumentation 影響時間作正式吞吐排名。

## 自動分工與 NUMA 的交付決定

首版使用 `miss_policy: fixed`；`auto` 明確拒絕，避免以未校準成本冒充智能調度。現有結果不足以建立按層／快取狀態／長度的穩健 cost buckets。下一步需測多 prompt／output 長度、tiny cache、worker 1／2／4、成本預測 holdout 和錯誤 fallback，再決定 auto。沒有先加入空殼 auto 或偷偷更改原始路由。

本次 native workers 8／12／16 都使用 `placement: system`，實際回報 group 0、mask `0xffffffffffffffff`。Windows 回報 processor groups 64 + 8；legacy NUMA 資訊不完整 (`numa_groups_complete=false`)。group 0 不等於 socket 0／NUMA node 0；尚未驗證 GPU locality、RAM first-touch 或單 node／雙 socket affinity。因此這是 **system placement thread 比較**，不是完成 NUMA 調校。

OLMoE adapter、B1 decode、Q4_K／Q6_K native 是此次範圍。其他架構、更多 GGUF types、Flash-Next、CPU prefill、跨 node placement、MTP／DFlash、跨請求 prefix cache、多 active requests 保留後續。

## 驗證、檔案與重現

Python 完整回歸 **339 passed，19.83s，無 skips**；一個既有 Starlette TestClient deprecation warning。涵蓋模型、量化／native ABI、route／cache、memory budgets、events／取消／生命週期、設定與 API 契約。前端測試、TypeScript／Vite 正式建置與真實服務／瀏覽器驗證的最後結果見下方交付 receipt。

真實 CPU profile 載入 **33.94 秒**。`reports/cpu-live-api.json` 的 7 項檢查全部通過：discovery／health／models／metrics／About、SDK 非串流、raw SSE、SDK SSE、context HTTP 400、SSE 中斷後下一請求、最後請求紀錄與指標。這些生成使用實際 OLMoE，非 mock；輸出包含 `hello` 並有實際 token usage。

前端 **27 tests passed**，TypeScript `tsc --noEmit` 與 Vite build 通過；小 workspace 現在顯示 **47.4 KiB**，不再四捨五入成 0 MiB。

內建瀏覽器實際測試 Chat 生成 `The capital of France is Paris. It`（8 output tokens，輸出上限刻意設 8），引擎 decode **1.20 t/s**、TTFT **8.24s**、總耗時 **14.07s**。這筆自由生成是功能／UI 證據，不加入 matched benchmark 排名。測試後將瀏覽器 temperature／output 上限恢復為 0.6／256。

Monitor 顯示累計 CPU **782/782**、GPU **1138/1138** 群組完成，CPU jobs **0/1**；About 顯示 ggml_quant、8 workers、75% fixed miss、context2048，沒有瀏覽器 warning／error。`reports/cpu-live-ui.json` 的 9 項可見內容／console 檢查通過；Chat／Monitor／About 截圖位於 `reports/screenshots/cpu-*.jpg`，AX文字位於 `reports/cpu-ui-*.txt`。

最後 receipt：`reports/cpu-delivery-validation.json` passed=true，核對執行中的實際 profile／模型 hash、5 個完成請求（含 1 個 web）、CPU／GPU 完成計數、有界 workspace、無 active CPU job、history 不含 prompt／回答、品質／benchmark完整與實際 device overlap 證據。服務目前以 CPU profile 在127.0.0.1:8082執行；這不是 Windows 自動啟動服務。

![CPU 分工監控](../reports/screenshots/cpu-monitor-detail.jpg)


各階段使用獨立 commits；原生核心、事件排程、監控、benchmarks／quality harness、lifecycle／capacity fixes 與 docs 都可逐段審查。沒有推送到遠端。

```powershell
# 回歸測試與前端建置
.\test_layerferry.bat

# 冷快取 matched benchmark；profiler 為另一筆測試
& .\.venv\Scripts\python.exe benchmarks/hybrid_decode.py --profiles gpu native8-sync native8-overlap native12-overlap native16-overlap native8-f25 native8-f75 native8-f100 native8-cache0 --repetitions 3 --decode-tokens 16 --decode-cache clear --output reports/hybrid-decode.json

# 由 GPU-only 生成種入熱快取
& .\.venv\Scripts\python.exe benchmarks/hybrid_decode.py --profiles gpu native8-f75 native8-f100 --repetitions 3 --decode-tokens 16 --decode-cache seeded --output reports/hybrid-decode-seeded.json

# 啟動服務後，真實 OpenAI SDK／SSE／取消檢查
& .\.venv\Scripts\python.exe scripts/validate_live_api.py --report reports/cpu-live-api.json
```

原生來源、建置與授權：[native/cpu/README.md](../native/cpu/README.md)。架構：[CPU-HYBRID.md](CPU-HYBRID.md)、[ARCHITECTURE.md](ARCHITECTURE.md)。完整原始結果包括 `cpu-reference-first.json`、`cpu-native-first.json`、`hybrid-decode.json`、`hybrid-decode-seeded.json`、`cpu-model-quality.json`、`cpu-model-quality-f75.json`、`cpu-fixed-routes.json`、`hybrid-benchmark-ram.json` 以及 API／UI／trace 證據。
