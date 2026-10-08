---
title: "LayerFerry：CPU 專家計算與混合排程規格"
version: "V0.2"
createdDate: "2026-10-07"
lastUpdated: "2026-10-07"
status: "CPU 後端與固定混合 decode 已實作；進階調校範圍見 CPU-STATUS"
author: "Codex"
---

> 歷史記錄：本文件保存先前 OLMoE／Qwen3／CPU 的設計或交付證據。第一版目前僅支援 Qwen3.8-Flash-Next；舊模型與 CPU hybrid 未啟用。現行範圍見 [README](../README.md) 與 [第一版驗收](FLASH-NEXT-V1.md)。

# 1. 概覽

本規格加入的是 **CPU 專家矩陣計算**。完整 GGUF 量化專家仍保存在 RAM；GPU 常駐 embedding、attention、router、LM head 與 KV。Decode 時，GPU 執行已快取專家以及適合搬入 GPU 的專家，CPU 從 RAM 直接計算部分未命中專家；兩路結果回到 GPU，依模型原有路由權重合併。

第一個實作與驗證目標仍是 OLMoE-1B-7B-0924-Instruct Q4_K_M。Prefill 第一階段沿用 GPU 路徑。混合模式維持單一 active request；這不是多請求併發、MTP 或 DFlash 的實作計畫。CPU 模式先保持 opt-in，GPU-only 是預設與比較基準。

## 1.1 實作前的硬體與現況基準

2026-10-07 以本機 CIM、專案 Python 和原始碼讀取確認：

| 項目 | 現況及設計影響 |
| --- | --- |
| CPU | 2 × Xeon E5-2697 v4，各 18 核心／36 執行緒，共 36／72；Torch 偵測 AVX2 |
| RAM | 127.90 GiB；可用容量須啟動時重查 |
| GPU | RTX 2080 Ti，22528 MiB VRAM；目前使用 Torch 2.6.0 + CUDA 12.4 |
| 模型 | 16 層、每層 64 experts、每 token 選 8；hidden 2048、intermediate 1024 |
| Expert projections | gate/up `[1024,2048]`、down `[2048,1024]`；48 個 layer projection tensors 中 40 個 Q4_K、8 個 Q6_K |
| 現有 CPU 工作 | GGUF 載入、tokenizer、路由分組、快取管理和搬移；尚未執行 expert 數學 |
| 現有 GPU 工作 | 非專家運算，以及所有 expert 的反量化、gate/up、SiLU、down、合併 |
| 現有設定 | context 2048、prefill chunk 128、packed GPU cache 2 GiB、`runtime.cpu_threads=8`、同步搬移 |
| 尚未確認 | Windows NUMA／processor group 拓樸、GPU 所在記憶體節點、每節點 RAM 頻寬 |

`Q4_K_M` 是模型量化配方名稱，後端必須依各 projection 的實際 tensor type 選 kernel。CPU socket 不可直接視為 NUMA node；72 個 logical processors 的 affinity 必須考慮 Windows processor groups。[Windows processor groups](https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups)、[NUMA 支援](https://learn.microsoft.com/en-us/windows/win32/procthread/numa-support)

現有短樣本報告只證明引擎可以生成；其中 GPU 反量化耗時明顯，因此加入 CPU 不保證提速。CPU 計算、activation 往返、同步與 GPU 反量化成本必須一起量測。融合 GPU kernel 可另行優化，不能把同時進行的改動全部算成 CPU 的收益。

## 1.2 方案比較與決定

| 方案 | 用途 | 決定 |
| --- | --- | --- |
| 有界 FP32 反量化＋CPU matmul | 容易建立 projection／expert 正確性基準；反量化與 matmul 成本仍須實測 | 先實作，作 oracle 與串接測試 |
| 小型 C++ extension 重用 ggml CPU quant kernels | 直接讀 packed 權重；需固定版本、處理 activation 量化、GIL、執行緒和 Windows 建置 | 第二階段效能候選 |
| 自寫 AVX2 SIMD | 可精調 packing／kernel，維護與驗證成本較高 | profiler 證明必要後再考慮 |

LayerFerry 繼續自行管理模型、路由、快取、KV 和服務。原生 extension 只提供低層 expert 計算，不接入另一個完整模型推理執行器。

## 1.3 V0.2 的實際交付邊界

已交付 A–E 的 CPU reference、native Q4_K/Q6_K expert、固定 miss 分配、同步／非同步 decode、hit reservations、有界輸入／輸出 rings、監控、取消與失敗清理。GPU-only 維持預設；CPU 是另一份啟動 profile。外部 execution mode 簡化為 `gpu_only`／`hybrid`，CPU math 由 `implementation` 選擇。

下文的 auto 成本模型、完整 NUMA placement、雙 socket local-memory 對照、大型 context／完整 benchmark 矩陣仍是後續設計，**不是本版已啟用功能**。本版固定政策以同條件測量選 profile；未建立對各 cache-hit/miss bucket 有效的成本校準時，`miss_policy=auto` 會明確報錯，不以固定比例冒充自動排程。CPU recoverable error 目前中止該請求並排空資源，沒有自動重算到 GPU；非 B1 decode 回到 GPU 路徑，buffer 預算不足在建置／容量檢查時拒絕。

Windows 查到 64＋8 logical processor groups；本次 native workers 實際均在 group 0，未鎖 affinity。舊式 NUMA fallback 不提供跨 group 完整節點圖，About 以 `numa_groups_complete=false` 回報；GPU／權重 locality 未知。8／12／16 workers 比較僅代表 system placement，不能稱為單 node 或雙 socket benchmark。

原生 activation 會再量化成 Q8_K，FP32 中間計算回傳 GPU FP16；這與 GPU-only 精度不同。單 expert oracle、整模型 teacher-forced logits 和路由漂移分別驗證，品質結論只限報告內樣本。

# 2. 系統架構

```mermaid
flowchart TD
    Model[OLMoE attention / router：GPU] --> Routes[凍結每層路由與快取快照]
    Routes --> Dispatcher[Expert dispatcher：inference owner]
    Store[RAM：不可變 packed experts] --> CPU[CPU backend：有界工作區]
    Store --> Cache[GPU packed cache / bounded scratch]
    Dispatcher --> Cache
    Dispatcher --> Input[所需 activation rows：GPU 至 pinned RAM]
    Input --> CPU
    Cache --> GPU[單一 GPU compute lane]
    CPU --> Output[pinned CPU outputs 至 GPU]
    GPU --> Join[所有選中 expert 齊備]
    Output --> Join
    Join --> Merge[模型規則：固定順序加權合併]
    Merge --> Next[下一層 / 下一個 token]
```

CPU 與 GPU 共用一份不可變的 RAM 量化權重來源；GPU 可持有其 packed 快取副本。CPU jobs 不操作 CUDA、LRU 或 KV。排程、租約、CUDA events 和合併由推理 owner thread 管理。模型 adapter 保有路由與合併數學的定義。

## 2.1 已交付模組與責任

以下位置已實作；實測證據與後續範圍見 [CPU-STATUS.md](CPU-STATUS.md)。

| 檔案／模組 | 預定責任 |
| --- | --- |
| `src/layerferry/backends/cpu_reference.py`（新增） | 有界 FP32 reference expert；tile 反量化與數值基準 |
| `src/layerferry/backends/cpu_quant.py`（新增） | optional native extension 介面、dtype／shape 驗證 |
| `native/cpu/`（新增） | 固定 Zig/Clang 建置、C ABI DLL、quant executor、單一 native thread pool |
| `src/layerferry/runtime/route_plan.py`（新增） | immutable routes／CPU-GPU 分配與 request generation ID |
| `src/layerferry/runtime/expert_dispatcher.py`（新增） | 整層專家排程、hit reservations、join 與模型 merge 呼叫 |
| `src/layerferry/memory/hybrid_buffers.py`（新增） | 有界 pinned input/output、GPU result arena、事件生命週期 |
| `src/layerferry/runtime/cpu_topology.py`（新增） | CPU features、NUMA／processor groups、可選 affinity 描述 |
| `models/olmoe.py`（修改） | scalar callback 改為 layer seam；保留原始 routing weights 和 merge helper |
| `memory/expert_cache.py`（修改） | owner-thread residency snapshot／hit reservation，不讓 CPU routes 改動 cache |
| `memory/planner.py`、`runtime/runner.py`（修改） | CPU／pinned／VRAM 預算、backend 生命週期、取消清理 |
| `config.py`、`observability/metrics.py`（修改） | opt-in 設定、可用 backend、route 與 overlap 指標 |
| `web/src/pages/MonitorPage.tsx`、`AboutPage.tsx`（修改） | 顯示實際 CPU 計算、分工和數值模式 |
| `tests/`、`benchmarks/hybrid_decode.py`、`scripts/build_cpu_backend.ps1` | 正確性、取消、建置及同條件 benchmark |

## 2.2 必須保留的不變條件

- 每個選中的 token-expert contribution 恰好接受、加權、合併一次；失敗 attempt 可按規則重算，但不接受其失敗輸出。不減 top-k、不重新正規化 routing weights。
- 一份 GPU gate/up/down workspace、一條 GPU compute lane；不直接並行覆寫同一工作區。
- 完整 packed experts 保留在 RAM；不建立全模型 dense FP16／FP32 expert cache。
- 請求有自己的 KV，仍是一個 active request＋四個等待請求。HTTP 契約不因 CPU 排程改變。
- CPU/GPU 結果都齊備後才合併；同一層完成才進下一層。

# 3. 功能規格

## 3.1 CPU 專家後端

### 3.1.1 功能描述

從 `PackedExpert` 讀取 gate/up/down，執行 `down(silu(gate(x)) * up(x))`，返回未加路由權重的 CPU 結果。先提供 FP32 reference，再提供 Q4_K／Q6_K native 候選。

### 3.1.2 功能用法

以獨立 projection／expert 測試啟用；之後提供強制 CPU decode 的測試設定，最後由 hybrid dispatcher 選取部分 miss。一般服務預設仍使用 GPU-only。

### 3.1.3 介面／元件命名規範

`CPUExpertBackend.execute_batch(jobs, cancel_token)` 接受 CPU contiguous activations、不可變 packed weights 和預先配置的輸出／scratch；回傳帶 expert key 與 request generation ID 的完成結果。`reference_fp32` 與 `ggml_quant` 是不同數值模式。

### 3.1.4 業務規則與限制

首版 native 必須同時支援實際模型的 Q4_K、Q6_K；不把 Q4_K_M 當 dtype。FP32 reference 使用 FP32 權重與中間運算，不宣稱與現有 GPU FP16 bitwise 相同。native Q4_K／Q6_K dot 候選使用 Q8_K activation，須另驗證其誤差。

## 3.2 每層混合分配與快取

### 3.2.1 功能描述

先保留所有已命中的 GPU experts，再把部分未命中 experts 分給 CPU。CPU 執行期間，GPU 在單一 compute lane 執行自己的工作。Prefill 第一階段沿用 GPU-only。

### 3.2.2 功能用法

先測固定 miss 比例 0%、25%、50%、75%；100% 只作強制 CPU 對照。收集成本後提供 `auto`。比例表示 route expert groups 的實驗分配，不是 CPU 使用率，也不是永久最佳設定。

### 3.2.3 介面／元件命名規範

`LayerRoutes` 記錄 layer／phase／token indices／原始 weights；`RoutePlan` 增加 placement。`ExpertDispatcher.execute_layer()` 回傳完整 merged GPU output；合併數學由模型 adapter 的 helper 定義。`gpu_only` adapter 保留原有執行順序作基準。

### 3.2.4 業務規則與限制

所有 GPU hits 在任何 miss admission 前 reserve，避免被較早執行的 miss 淘汰。GPU misses 逐個 acquire／release，不一次占住超過容量的 leases。CPU-assigned misses 不呼叫 GPU `cache.acquire()`。auto 需保留有界 GPU miss admission／promotion 機會，避免 CPU 路由使 GPU cache 永遠無法學到熱門專家。

## 3.3 搬移、合併與取消

### 3.3.1 功能描述

CPU 所需 activation rows 每層只複製一次；CPU 未加權輸出傳回 GPU，以固定 expert ID 順序和原有 dtype 規則合併。取消或例外時，排空已提交工作後回收資源。

### 3.3.2 功能用法

先接同步路徑驗證結果，再加入 pinned D2H／H2D 和事件控制。事件時間線證明 CPU/GPU 真正重疊後才報告 overlap。

### 3.3.3 介面／元件命名規範

`HybridBufferLease` 追蹤 input_ready、CPU future、output_copy_done、merge_done 和 generation ID。`LayerResultArena` 容納本層完整結果。lease 僅在 CPU 和 CUDA 使用者都完成後釋放。

### 3.3.4 業務規則與限制

CPU 不可在 D2H 完成前讀 pinned input；GPU merge 不可在 result H2D 完成前讀 output。完成順序不得改變合併順序。取消不回傳部分層結果、不觸發重試；下一請求開始前必須無遺留 CPU jobs、leases 或 copy events。

## 3.4 執行緒與 NUMA

### 3.4.1 功能描述

使用一個有界 CPU job 執行器和一個 native worker pool，避免每個 expert 都自行建立完整 BLAS／ggml thread team。記錄並可控制 CPU node、processor group 和記憶體 placement。

### 3.4.2 功能用法

FP32 reference 先用一個 job、受控 intra-op threads；native 先測 1／2／4 作 kernel 曲線，再比較單個 NUMA node 的 8／12／16 workers。雙 CPU 只在確認拓樸、記憶體 locality 後比較。

### 3.4.3 介面／元件命名規範

`CPUPlacement` 使用 `(group_id, processor_number, numa_node)`，不使用假定所有 CPU 都在同一 64-bit mask 的索引。`native_threads` 表示一個 pool 的總 workers；`max_inflight_jobs` 表示 expert jobs 數。

### 3.4.4 業務規則與限制

現有 `runtime.cpu_threads` 是 Torch intra-op，不能當成 CPU expert workers。全局 thread 設定只在初始化設定；不能每個 job 動態改。預留 CPU 給 GPU submission、HTTP 和系統；72 logical threads 不直接作預設。不得無預算複製全模型到第二 node。

## 3.5 設定、監控與效能判定

### 3.5.1 功能描述

增加顯式 execution mode、backend、thread／buffer budget；Monitor 分別報告路由分工、實際計算、搬移、等待與整層耗時。

### 3.5.2 功能用法

使用獨立測試 profile，先 `gpu_only`、再 `cpu_reference`、固定分配、native、auto。About 顯示啟動時的有效設定與 native revision；Chat／OpenAI API 不加入每請求 placement 參數。

### 3.5.3 介面／元件命名規範

新增 `expert_execution`、`cpu_backend`、`hybrid_buffers` 設定節；狀態 API 新增 `expert_execution` 摘要與 `hybrid` 指標。既有 cache hit/miss 和 timing 欄位的語意保持一致。

### 3.5.4 業務規則與限制

現行設定 parser 不接受新欄位：本文件 YAML 只能當預定介面，尚不可貼入 `configs/default.yaml`。未安裝 native backend 而明確要求它時，啟動須清楚報錯，不默默換成另一種數值模式。auto 只能選已通過品質與容量驗證的 backend。

# 4. 技術詳細設計

## 4.1 CPU 專家後端

### 4.1.1 資料庫設計

不新增資料庫。使用現有 immutable `PackedExpert`／`PackedTensor`，新增 backend capabilities、workspace plan 與完成結果的記憶體資料結構；不得讓 native job 保存無 owner 的 raw pointer。

### 4.1.2 程式處理邏輯

FP32 reference 分輸出 rows 反量化。以 64 rows 為初始 tile：gate/up 每片 dense 512 KiB，down 每片 256 KiB；另外保留本批 gate/up/mid/output。完整 expert 三個 FP32 投影為 24 MiB，reference 不長期保存此 dense 副本。

native 只接受已驗證的 contiguous FP32 input 與 packed bytes，依 projection type 呼叫量化 dot。Q4_K、Q6_K 的 block 分別是 256 values／144 bytes、256 values／210 bytes；gate/up row bytes 為 1152／1680，down 為 576／840，以固定版本的 `ggml_row_size` 再核對。

Q4_K／Q6_K 的 ggml CPU dot 路徑使用 Q8_K activations、F32 output。native math policy 為 gate/up Q8_K dot→FP32、SiLU 與乘法→FP32、mid→Q8_K、down dot→FP32，GPU join 才轉 FP16。gate/up 可共用一次輸入量化。這是新增的 activation 近似，需相對 FP32 oracle 另作品質評估。reference compatibility 支援 F32／F16／Q4_K／Q6_K；native 首版只宣告 Q4_K／Q6_K，不能把 loader 支援表當作 native capabilities。[CPU type traits](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)、[block 定義](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)

extension 固定 ggml commit，包含授權 notices；不能假定內部 type-trait ABI 跨版本穩定。只連結所需 ggml 基礎／CPU kernels，不使用 llama 模型執行器。[ggml CPU header](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-cpu.h)

### 4.1.3 API 規格

內部 native 線性接口候選：`linear(packed, type, out_features, in_features, x_f32, workspace, cancel) -> y_f32`。進入 kernel 前驗證 enum whitelist、input `[B,K]`／output `[B,N]`、packed bytes=`N × ggml_row_size(type,K)`、Q4_K／Q6_K 的 `K % 256 == 0`、contiguous／dtype／不重疊、尺寸乘法溢位與 finite input；返回前驗證 finite output。不合法輸入回傳錯誤，不能觸發 native assert 終止程序。首版 x86 dot 用 `nrc=1`，batch／output rows 由 wrapper／pool 展開。[x86 quant kernels](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c)

release GIL 後只碰 native buffers，cancel 用原生 flag／tile 邊界檢查；Python owners 在 job 完成前保持存活。此處無新增 HTTP API。[pybind11 GIL 指引](https://pybind11.readthedocs.io/en/stable/advanced/misc.html)

## 4.2 每層混合分配與快取

### 4.2.1 資料庫設計

不新增資料庫。`LayerRoutes`、`ResidencySnapshot`、`RoutePlan` 為每層不可變表，key 至少包含 model identity／layer／expert；CPU jobs 帶 request generation ID。快取租約與 LRU 由 inference owner 操作。

### 4.2.2 程式處理邏輯

先凍結 routes，擷取 residency 並保護全部 GPU hits；計畫 CPU misses，排入 D2H，再提交 CPU 工作。GPU 先執行並釋放 hits，再逐個 acquire 其餘 GPU misses。GPU outputs 保存在受預算限制的 result arena，待 CPU outputs 齊備後按原 expert ID 順序 merge。

CPU submit 採 nonblocking admission：初始只提交最多 `max_inflight_jobs`，尚未提交的描述符保留在 owner。owner 在 GPU expert 提交之間 poll completion、排 result H2D，等對應 ring slot 可用後再提交下一 CPU job；不得先阻塞提交／等待所有 CPU jobs 才開始 GPU 工作。GPU lane 排完才 drain 剩餘 CPU 工作；drain 在剩餘 GPU kernels 執行期間仍可推進 CPU。若同步點阻止有效重疊，必須在 timeline 中呈現。

成本桶以 quant types、projection shape、expert batch rows、CPU topology／threads、cache 狀態區分：

```text
GPU miss ≈ queue + staging + packed H2D + dequant + GEMM
CPU miss ≈ shared activation D2H + queue + CPU compute + result H2D
layer objective ≈ max(GPU lane finish, CPU lane + transfers finish) + merge
```

實際排程以整層 makespan 為目標；shared D2H 不重複算八次，copy lane／PCIe 競爭納入估算。未建立有效樣本、成本接近或配置不符時使用 GPU。auto 使用 EMA 與切換 margin；只用性能測量或獨立 calibration 取得成本，禁止重複合併 calibration 的輸出。

### 4.2.3 API 規格

`cache.snapshot_and_reserve_hits(keys)` 在 owner 上完成一致的分類與 reservations；`execute_layer(flat, routes, cancel)` 產生完整 GPU output。snapshot 分類、acquire 成功、CPU/GPU assignment 是三種不同事件，不能共用同一統計分母。RoutePlan 保留原 placement；fallback 另記 attempt／effective placement，不覆寫原分配的統計。

## 4.3 搬移、合併與取消

### 4.3.1 資料庫設計

不新增資料庫。buffer pool 記錄 state、capacity、generation ID、CPU 使用者、CUDA completion events。容量檢查包含 CPU workspace、pinned rings、GPU gather/result arena 和 lease metadata。

### 4.3.2 程式處理邏輯

CPU 路由的 unique token rows 先 gather，再作一次 D2H；現有 FP16 activations 在 CPU 轉成 contiguous FP32，轉換工作區也計入預算。owner 確認 input_ready 後把工作交給 CPU；GPU 的 expert lane 同時推進。CPU 專屬 output 完成後，owner 作 H2D；compute stream 等待 copy event。CPU F32 output 在 GPU 轉成現行 FP16 expert output dtype，再執行原權重乘法與 `index_add_`。不在本切片順便改成 FP32 accumulation。

固定順序僅消除完成順序帶來的差異；CPU/GPU accumulator、F16 rounding、Q8_K activations 仍可能使 logits 不同。跨 stream tensors 保持有效 reference 並處理 allocator 的 stream 使用；不能只依 Python scope 推斷 copy 已完成。[PyTorch 2.6 CUDA streams](https://docs.pytorch.org/docs/2.6/notes/cuda.html#cuda-streams)

輸入／輸出採兩槽有界 ring 作候選；池內記憶體不足時在 dispatch 前回到 GPU，不隨路由量無限制新增 pinned allocation。result arena 上限按 `token_count × top_k × hidden_size × output_bytes` 加 metadata 計畫；第一版 hybrid 僅 decode B=1，避免把長 prefill 的結果容量混入首階段。

Pinned input 等 D2H 完成且最後 CPU reader 結束才可回收；pinned output 等 CPU writer 和 H2D 完成；GPU result arena 等最後 merge consumer 的 `merge_done` 才可回收。共享 input 保有 reader 計數，不隨第一個 CPU job 完成就釋放；output_copy_done 不等於 merge_done。

取消時停止提交，取消尚未開始的 CPU jobs；已進 native compute 的工作以安全邊界結束。排空 CPU jobs、copy events 和 GPU consumers，再釋放 reservations／KV。CPU 可恢復錯誤僅在輸出尚未 merge、已清理該 job 且保留其輸入時重跑該 expert 到 GPU；否則中止請求。不得雙重 merge；CUDA device error 使 engine 進入錯誤狀態，`ready=false`，停止接續推理直到重新載入；CUDA 不可用時不能假裝已成功 drain，需讓服務保持錯誤狀態。

### 4.3.3 API 規格

`cancel_token` 貫穿 dispatcher、CPU backend、buffer pool。`drain_generation(id)` 在取消、失敗、unload 和下一請求前確保無舊使用者；過期 generation 的 completion 被拒絕。服務串流、取消和錯誤契約沿用目前 [WEB-API.md](WEB-API.md)。

## 4.4 執行緒與 NUMA

### 4.4.1 資料庫設計

不新增資料庫。啟動 report 記錄 Windows 版本／build、physical cores、logical CPUs、processor groups、NUMA nodes、GPU bus、每 worker 實際 group／mask 和 RAM allocation policy。未成功讀取的資訊標示 unknown，不能當成已設定。

### 4.4.2 程式處理邏輯

native 以單一 pool 對多個 CPU expert 的 output rows 分工，不建立每 expert 一個 pool。`max_inflight_jobs=1` 為初始候選；先量測再提高。reference 控制 Torch／BLAS intra-op；同條件 GPU-only benchmark 也固定同樣的 global thread 設定，避免混淆收益。

Windows 以 `GetLogicalProcessorInformationEx` 等 API 建立拓樸，優先查 `RelationNumaNodeEx`／完整 affinity，較舊 OS 以能力偵測採 fallback；native thread affinity 使用 group-aware API。Windows 不同版本的預設跨 group 行為不同，`placement=system` 不保證可以使用全部 72 threads。確認 GPU、CPU workers 與 RAM locality 後，才設定單 node placement；雙 socket 比較須記錄 packed weights 的 first-touch／實際 allocation policy。已有權重被 loader 放在另一 node 時，不能只改 affinity 就宣稱是 local-memory benchmark。[Windows 拓樸 API](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex)

CPU feature dispatch 先支持安全 baseline／AVX2。runtime 檢查須符合實際 compiler flags 所用特性，包括必要的 FMA／F16C／OS AVX state；Torch 的 AVX2 標籤不能代替 extension 自己的檢查。不假定 AVX-512；可攜建置不全局使用 `-march=native`。一律計入 per-thread scratch 和量化 input 工作區；首版不建立全模型 repacked 第二副本。

### 4.4.3 API 規格

`CPUPlacement` 初始允許 `system`；只有拓樸驗證和量測後允許具體 node／group／cores。native pool 的 threads 和 Torch intra-op 必須能獨立報告；禁止對同一設定同時解釋成 job 數和 math workers。

## 4.5 設定、監控與效能判定

### 4.5.1 資料庫設計

不改資料庫。設定 dataclasses 增加嚴格的 enum、bounds、backend availability 和容量驗證；metrics 新欄位採 additive schema。原有 cache acquire hit/miss counters 保持原意。

### 4.5.2 程式處理邏輯

現行介面範例；`auto` 仍拒絕啟用，僅接受經測試的 `fixed` 政策：

```yaml
expert_execution:
  mode: gpu_only          # gpu_only / hybrid
  hybrid_phases: [decode]
  miss_policy: fixed      # fixed / auto；auto 通過驗證後才能使用
  fixed_cpu_miss_fraction: 0.5   # 僅實驗候選
cpu_backend:
  implementation: reference_fp32 # reference_fp32 / ggml_quant
  native_threads: 8       # 單 pool 總 workers；候選值，非已測最佳值
  max_inflight_jobs: 1
  scratch_mib: 64         # 整個 CPU pool 上限；含所有 per-thread scratch
  placement: system      # 探查 NUMA 後才設定 affinity
hybrid_buffers:
  pinned_mib: 16          # input/output 合計硬上限，與權重 staging 分開
  ring_slots: 2
  gpu_workspace_mib: 64
```

reference 的 FP32 tile、native 的 Q8_K input、CPU output 和所有常駐 scratch 必須在 pool 上限內。啟動不能根據這些範例數字略過 capacity planner。明確要求不可用 backend 時報錯；mode=gpu_only 無須 native extension。

Monitor 新增 route expert groups／token-expert pairs、snapshot hit/miss、CPU/GPU assigned/completed、CPU queue/compute、activation D2H／result H2D／weight H2D bytes、join wait、layer wall time、CPU/GPU overlap、fallback reason、scratch／pinned peaks。About 顯示 math policy、ISA、threads、placement、ggml commit。CPU 資料搬移不等於 CPU 計算，利用率與計算時間分開呈現。

現有 GPU dequant 的 finite check 有 `.item()`，可使 owner 等待 GPU。事件及 CPU 時間線需包含這些等待；只建立 copy stream 不足以證明有效 overlap。重疊的 kernel/copy/CPU 時間總和可能大於 wall time，不用加總值當端到端耗時。

### 4.5.3 API 規格

`GET /api/status` 增加有效 execution mode 摘要；`GET /api/metrics` 的 `engine.hybrid` 增加上述 optional 指標；`GET /api/about` 回報有效 backend／設定。每請求 counters 若要放進 `latest_request`，必須另更新 serving worker summary，不能只改 engine metrics。`/v1/chat/completions` 的 model、sampling、usage、SSE 行為不變。Monitor 消費 snapshots，不為取得統計另作全域 CUDA synchronize。

# 5. 介面與工作流程

## 5.1 一個 decode layer

```mermaid
sequenceDiagram
    participant O as Inference owner
    participant C as Cache / GPU lane
    participant T as Copy lane
    participant P as CPU pool
    O->>O: 凍結 routes 和 placement
    O->>C: reserve 全部 GPU hits
    O->>T: 等 producer event，D2H unique rows
    T-->>O: input_ready
    O->>P: 提交 CPU expert jobs
    O->>C: GPU hits，再逐個 GPU misses
    P-->>O: unweighted CPU outputs
    O->>T: result H2D
    T-->>C: output_copy_done，compute stream wait
    O->>C: 模型 helper 按固定順序完整 merge
    C-->>O: layer 完成，釋放 buffers / reservations
```

此圖是預定依賴順序，不是已量測的 timeline。owner 等 input_ready 的方式先求正確，再以 profiler 決定是否需要更早提交 GPU hits 隱藏 input copy 延遲。

## 5.2 使用者操作

使用者選啟動 profile，About 看有效 CPU backend、math policy、threads 和 NUMA 狀態；Chat 與 API 保持相同用法。Monitor 讓使用者看 CPU 究竟算了幾個專家、是否重疊、是否真的提高端到端速度。未通過效能 gate 時，混合模式維持明確的測試選項。

# 6. 環境與運維

## 6.1 建置與版本

FP32 reference 沿用現有 Python／Torch／GGUF dependencies。native 使用專案內 Zig 0.14.1／Clang 19.1.7 和固定 ggml revision `3cf03257f219afbe7334045ff7c6a06ac68c627d`。建置階段產生 Windows x64 C ABI DLL，以 `ctypes.CDLL` 呼叫並釋放 GIL；無 PyTorch C++／Python extension ABI 相依，不在服務啟動時編譯。來源、compiler wheel 與 DLL SHA256 皆驗證。建置命令及授權見 [native/cpu/README.md](../native/cpu/README.md)。

新 backend optional；缺少編譯器不影響現有 GPU-only 服務。ABI 和來源版本不匹配時拒絕載入。執行期間 unload 必須先 join native pool／CUDA events，才釋放 store 和 pinned buffers。

## 6.2 資源與回退

保留目前 RAM／VRAM preflight，再加入 host scratch、pinned rings、GPU result arena 和 NUMA placement 所需峰值。以 bytes 計算，不能只看 worker 數；不 pin 全模型。CPU 候選不能在 RAM 不足時偷偷反量化或複製全模型。

`mode=gpu_only` 是明確回退。錯誤後能否恢復依 native job／CUDA 狀態決定，不把 device error 當成可忽略的單個 expert failure。第一階段不改 context、GPU cache 預算、queue depth、埠號或 API key 行為。

# 7. 測試與驗證

## 7.1 實作切片與交付順序

每一片改完、通過相關測試再 commit；上一片完成後才進下一片。

| 切片 | 交付內容 | 完成條件 |
| --- | --- | --- |
| A：整層接縫 | LayerRoutes／dispatcher seam、GPU-only adapter／模型 merge helper | 原有數學／快取／API 回歸通過；同 GGUF GPU-only 結果與先前對照一致 |
| B：CPU reference | FP32 tile 後端、有界 scratch、強制 CPU decode 對照 | Q4_K／Q6_K layout、projection、expert 正確；記憶體上限和全模型數值報告 |
| C：同步混合 | 快照／hit reservations、固定 miss 分配、同步 CPU-GPU join | 零／小快取、混合路由、恰好一次加权、錯誤／取消／下一請求隔離 |
| D：原生 CPU | pinned ggml extension、AVX2／baseline dispatch、單一 pool | native 對 Q8_K 同精度 oracle；另報 activation 量化誤差；品質 gate 通過 |
| E：實際 overlap | 有界 pinned rings／copy events、native GIL release、生命週期測試 | 延遲／反向完成仍正確；profiler 證明重疊；無 outstanding 使用者 |
| F：調校與 auto | 成本模型、Monitor／About、單 node／雙 socket 比較 | 同條件效能／品質／容量 report；有收益才選為建議啟動 profile |

Flash-Next adapter、額外 GGUF types、MTP／DFlash、多 active requests 另開後續規格；本次先驗證 OLMoE CPU expert 計算。

## 7.2 正確性與品質

- Block／projection：官方 NumPy 反量化 oracle；Q4 min、Q6 signed scales、nibble order、shape、tile 邊界、錯誤 buffer／type／尺寸。F32/F16 compatibility 分支也有測試。
- Native：先對同樣 Q8_K activation 的 scalar 參考測 kernel，再比較 Q8_K 和 FP32 activation；兩種誤差分開。
- 模型：固定輸入和 routing 的 expert/layer trace，再測真實 routing、teacher-forced logits、NLL、top-1／top-k 漂移與固定任務集。記錄近並列 token，不把自由生成字串不同直接視為同步錯誤。
- 先以小型 pilot 訂定各 math policy 容差和任務品質門檻，鎖定後才作正式候選品質／效能比較及 auto 測試。數值超標調查，不為讓新模式過關持續放寬；不能沿用 GPU-only 的單一容差冒充 CPU 量化品質已通過。
- 排程：每個原始 route contribution 恰好一次；不更改 top-k 或 weights；固定合併順序；GPU-only refactor 不能引入新的運算精度。

## 7.3 同步、容量與生命週期

測 cache capacity=0、只能容納一個 expert、2 GiB；selected experts 多於 quota；前面的 miss 不能淘汰已 reserve 的 hits。測 CPU 0%／100%／mixed、全 hits、反向 future 完成、延遲 D2H／H2D、錯誤 output、CPU backend 不可用。

在 D2H、CPU tile、result H2D、merge 前各注入取消／例外；驗證無殘留 tasks／leases／events、無舊 generation 污染、unload 不提早釋放 weights。取消與可恢復錯誤後下一請求正常；device error 後 `ready=false` 並拒絕接續推理，重新載入後再驗證。capacity planner 計入所有 pool、workspace 和 allocator 峰值，反覆請求無持續增長。

## 7.4 同條件效能報告

固定 GGUF hash、context／chunk／KV dtype、GPU cache、sampling／seed、CPU topology／threads、math policy 與冷／熱 cache 狀態。分三種結果：固定 routing trace replay 比較相同專家工作；teacher-forced 比較相同 token 序列的真實模型運算；自由生成比較端到端行為。teacher-forced 不保證 routing 相同，CPU 數值差異仍可能改變後續 hidden 和專家選擇，須報告 routing drift。

| 維度 | 首批候選 |
| --- | --- |
| Execution | GPU-only／CPU reference／native 固定分配／native auto |
| CPU thread 曲線 | 1／2／4，再單 node 8／12／16；雙 socket 另報 |
| Miss 分配 | 0／25／50／75%；100% 作 debug 對照 |
| Prompt／output | 32／256／1024 token prompt；32／128 token output，總長不超過 2048 |
| Cache | 0／tiny／2 GiB；cold 與 warm 分開 |
| Transfer | sync 和 events 控制的 async 分開 |

每組交替執行基準與候選，至少 3–5 次；報告 TTFT、prefill t/s、decode t/s、median、p95 layer latency、CPU queue／kernel、weight H2D／activation D2H／result H2D、dequant、join wait、wall time、RAM／pinned／VRAM peak 與 timeline。decode 統一註明 output tokens 或 forward steps 的分母，避免首個 token 歸屬不同。

效能 gate 候選為代表性短 decode median 至少提高 10%、TTFT median 不退步超過 5%，並通過品質／容量／取消檢查；正式量測前鎖定 workload 和門檻，樣本不足或波動過大不能宣稱已過關。無收益則保持 GPU-only 建議設定，保留已驗證 CPU backend 作測試用途。不預先承諾 tokens/s，也不把小模型結果外推到 Flash-Next。

# 8. 附錄與變更記錄

## 8.1 術語表

| 名稱 | 定義 |
| --- | --- |
| CPU expert compute | CPU 真正執行 gate/up/SiLU/down，與僅 RAM 保存／搬移權重不同 |
| LayerRoutes／RoutePlan | 模型原始路由與不可變 CPU/GPU 分配 |
| Route group | 同層同 expert 的 token rows；與 token-expert pairs 分開計數 |
| Residency snapshot | 本層分配前一致的 GPU cache 命中狀態 |
| Join | 所有 expert 結果可用後的同步點；不是提前輸出部分結果 |
| NUMA locality | CPU workers 與所讀記憶體位於近端 node；不能僅用 socket 編號推定 |
| Q8_K activation | native quant dot 的中間輸入量化；與 GGUF 權重量化分開 |
| Math policy | 權重／activation／中間／輸出／累加精度與後端 revision 的完整定義 |

## 8.2 參考文件

- [現有架構](ARCHITECTURE.md)、[第一版實作與測試報告](IMPLEMENTATION.md)、[Web／API 規格](WEB-API.md)、[模型儲存](MODEL-STORAGE.md)。
- 現有 source：`models/olmoe.py`、`runtime/runner.py`、`memory/expert_cache.py`、`memory/planner.py`、`weights/store.py`、`config.py`；位置均在 `src/layerferry/`。
- [ggml CPU type traits](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)、[x86 quant kernels](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c)、[block layouts](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)、[CPU header](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-cpu.h)。這些是 2026-10-07 查閱的來源，實作前另固定 commit，不以 master 作依賴 pin。
- [PyTorch 2.6 CUDA streams](https://docs.pytorch.org/docs/2.6/notes/cuda.html#cuda-streams)、[pybind11 GIL](https://pybind11.readthedocs.io/en/stable/advanced/misc.html)、[Windows processor groups](https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups)、[Windows NUMA](https://learn.microsoft.com/en-us/windows/win32/procthread/numa-support)。
- [Strata DETAILS](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md) 作 CPU/GPU expert 分工參考；本規格的分配比例、backend 和開發順序是 LayerFerry 的設計，未複製固定比例作最佳值。

## 8.3 變更記錄

| 版本 | 日期 | 說明 |
| --- | --- | --- |
| V0.1 | 2026-10-07 | 規劃 CPU reference／native expert 後端、單 GPU lane 混合 decode、快取 reservations、事件／取消、有界記憶體、雙 Xeon NUMA 調校、數值品質與效能 gate；尚未實作。 |
| V0.2 | 2026-10-07 | 交付 CPU reference、固定來源 native DLL、固定混合 decode／事件控制、生命週期清理及 Monitor／About；修訂實際介面與建置方式，區分已交付與 auto／NUMA 後續設計。 |
