> 歷史開發參考：第一版僅支援 Qwen3.8-Flash-Next，尚未啟用 Q2_0 CPU expert hybrid。此處保留 Q4_K／Q6_K 原生核心的建置與測試紀錄，不是本版安裝步驟。現行範圍见 [README](../../README.md)。

# LayerFerry 原生 CPU 專家後端

本目錄提供已實作的 Windows x86_64 CPU 專家計算：直接讀取 RAM 中的 Q4_K／Q6_K packed 權重，執行 gate／up、SiLU、down，回傳未加路由權重的 FP32 結果。LayerFerry 的模型 adapter、GPU、KV、路由與服務仍由自己的 Python 引擎管理。

CPU 後端是 optional。`expert_execution.mode: gpu_only` 不需要這個 DLL；`hybrid` 搭配 `cpu_backend.implementation: ggml_quant` 時才會建立原生後端。GPU-only 仍是效能與數值比較基準；加入 CPU 是否提速請看實際 benchmark 報告。

## 實作與來源

| 項目 | 實際內容 |
| --- | --- |
| 原生程式 | [quant_executor.cpp](quant_executor.cpp)：C++17、固定 worker pool、取消 flag、C ABI |
| Python binding | [cpu_quant.py](../../src/layerferry/backends/cpu_quant.py)：`ctypes.CDLL`、輸入驗證、owner／取消生命週期 |
| 產物 | `build/layerferry_cpu.dll` 與 `build/build.json` |
| ABI | `1`；wrapper 同時檢查 ABI、來源 revision 與 DLL SHA256 |
| 數學模式 | `q8_k_activations_fp32_intermediate` |
| Kernel | 安全 baseline，以及 runtime 檢查通過才使用的 AVX2＋FMA＋F16C |
| 平台 | 目前只交付 little-endian Windows x86_64 |

採用的 ggml／llama.cpp 來源固定為 commit [`3cf03257f219afbe7334045ff7c6a06ac68c627d`](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d)。[source.lock.json](source.lock.json) 記錄每個 vendored 檔案的 SHA256；[build_native.py](build_native.py) 驗證後抽取 Q8_K reference quantizer、Q4_K／Q6_K generic dot，以及原始 x86 SIMD helper／dot。沒有連入完整 llama 模型執行器、圖執行器或 Torch C++ ABI。

上游 MIT 授權及 copyright 位於 [vendor/LICENSE](vendor/LICENSE)，取用範圍記錄於 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。工具鏈有自己的授權，安裝後位於 `tools/ziglang` 內。

`ctypes.CDLL` 呼叫原生函式期間會釋放 Python GIL；這讓 dispatcher 的 CPU job 可以與 GPU 提交工作並行，但不表示每個 workload 都能有效重疊或提速。[Python 3.12 ctypes 文件](https://docs.python.org/3.12/library/ctypes.html#ctypes.CDLL)

## 安裝專案內工具鏈與建置

以下命令都從 `C:\Users\win10\Desktop\LayerFerry` 執行，並使用既有 `.venv`。首次建置：

```powershell
Set-Location 'C:\Users\win10\Desktop\LayerFerry'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_cpu_backend.ps1 -InstallCompiler
```

腳本只在 compiler 不存在時，下載固定的 `ziglang-0.14.1-py3-none-win_amd64.whl`，核對 SHA256，再用專案 Python 的 `pip --no-deps --target native/cpu/tools` 安裝。wheel SHA256 為：

```text
e4f7e089a44d5ce34181853a90cdb8456e63c6640f5d44b844a117055326c375
```

這不修改 global PATH，不安裝到系統 Python，也不需要全域 MSVC／CMake。compiler 的完整路徑是 `native/cpu/tools/ziglang/zig.exe`。若要選另一個現有 Python，可傳 `-Python 'C:\path\python.exe'`。

工具鏈已存在時，重建使用：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_cpu_backend.ps1
```

建置腳本檢查來源 hashes 和 Zig 版本，再產生 baseline／AVX2 object、DLL 與 build metadata。`tools/`、`build/` 是 Git 忽略的本機檔案，換電腦需要重新準備或交付符合驗證的產物；服務啟動不會偷偷下載或編譯。

重建前先停止使用這個 DLL 的 LayerFerry 程序，避免 Windows 對已載入 DLL 的檔案鎖。`DLL checksum mismatch`、`revision or ABI mismatch` 必須用相符來源重建；不能只手動修改 `build.json` 讓驗證通過。來源 hash 不符時先查明修改，不以未固定的 master 檔案覆蓋 vendor。

## 設定與啟動

實際測試 profile 位於 [configs/hybrid-native.yaml](../../configs/hybrid-native.yaml)。其 CPU 相關設定包含：

```yaml
expert_execution:
  mode: hybrid
  hybrid_phases: [decode]
  miss_policy: fixed
  fixed_cpu_miss_fraction: 0.75
  overlap: true
cpu_backend:
  implementation: ggml_quant
  native_threads: 8
  max_inflight_jobs: 1
  scratch_mib: 64
  placement: system
hybrid_buffers:
  pinned_mib: 16
  ring_slots: 2
  gpu_workspace_mib: 64
```

本次短序列、固定 teacher-forced token 的冷／熱快取測試，推薦 8 個原生 workers、`fixed_cpu_miss_fraction: 0.75` 與 `overlap: true` 的組合。`0.75` 代表將 75% 的未命中專家群組分配給 CPU，不是 CPU 使用率；這項建議只適用於已測 workload，不能視為所有模型、序列長度或快取狀態的最佳比例。實測速度、品質與限制見 [CPU 測試報告](../../docs/CPU-REPORT.md)。首版混合路徑針對 single-token decode；prefill 與不符合混合條件的工作走 GPU 基準路徑。

啟動完整、已建置的專案：

```powershell
& .\.venv\Scripts\python.exe -m layerferry.cli --config .\configs\hybrid-native.yaml serve
```

`native_threads` 是一個常駐原生 worker pool 的總數；`runtime.cpu_threads` 是 Torch intra-op threads；`max_inflight_jobs` 是原生 expert jobs 的同時執行數，三者不同。不要把它們相乘當成有益的 CPU 核心使用量。

## 精度、記憶體與 CPU placement

原生 Q4_K／Q6_K dot 使用 **Q8_K activation**。hidden 先量化為 Q8_K，gate/up dot 回到 FP32，再做 FP32 SiLU 與乘法；中間 activation 再量化為 Q8_K，down dot 回傳 FP32。GGUF 權重量化沒有因此改名或升精度，這也不是 lossless 的 FP32 reference。CPU 結果在 GPU 合併前依模型規則轉成 FP16。

測 native kernel 時要先與同樣 Q8_K activation 的 oracle 比較；比較 FP32 reference／GPU FP16 時，要另報 activation 量化和其他算術造成的漂移。greedy 字串相同不代表全面品質通過，字串不同也不能單獨證明排程錯誤。

`scratch_mib` 計入回傳 output、mid、Q8_K input/mid buffers 和每 worker 的有界 local-state allowance；不包含借用的 hidden／packed weights、Python／allocator overhead 或 OS thread stacks。輸出每次獨立持有，沒有持續反量化或 repack 的全模型第二副本。pinned activation/result rings 和 GPU arena 則由 dispatcher 的獨立預算管理。

目前 `placement: system` 使用 Windows 的系統排程，並讀回每個 worker 的 `GetThreadGroupAffinity`；尚未主動設定 NUMA node、指定 cores 或記憶體 first-touch placement。2026-10-07 本機一次 8-worker 初始化實際讀到所有 worker 都在 group 0、mask `0xffffffffffffffff`。這個 mask 表示允許的 affinity 範圍，不表示每個 worker 正在使用 64 個核心；換程序或電腦須重新讀取。

group 0 不等於 NUMA node 0 或 CPU socket 0，也不證明 RAM／GPU 位於近端。legacy NUMA 查詢若回報 `numa_groups_complete: false`，不能據此宣稱完整 node/group 對應。About 顯示實際 workers／ISA／groups；Monitor 顯示 CPU 專家完成群組和 compute time，CPU 使用率另列。

## 驗證與能力邊界

CPU-only 原生測試命令：

```powershell
& .\.venv\Scripts\python.exe -m pytest tests\unit\test_cpu_native.py -q
```

測試涵蓋 baseline／SIMD、Q4_K／Q6_K 組合、Q8_K activation oracle、owned output、scratch budget、invalid ABI inputs、finite checks、取消與下一次執行。DLL 不存在時這組 optional 測試會 skip；必須查看結果，不能把 skip 當成功驗證。完整模型的 logits／品質、CPU-GPU join／取消、matched throughput 必須另外驗證。

Kernel 只支援相容的 rank-2 Q4_K／Q6_K projections，row widths 為 256 的倍數。F32／F16 compatibility 是 `reference_fp32` 後端的功能；原生後端目前不支援那些類型或任意 GGUF 量化種類。整個引擎本次的模型 adapter 是 OLMoE；擁有一份 GGUF 或同為 MoE 不表示可直接載入。Flash-Next、其他模型架構、更多 quant types、MTP／DFlash，以及經驗證的跨 NUMA placement 是後續工作。

相關文件：[CPU 混合架構規格](../../docs/CPU-HYBRID.md)、[引擎架構](../../docs/ARCHITECTURE.md)。
