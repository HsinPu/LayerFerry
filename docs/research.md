# LayerFerry 推論引擎研究與實驗設計

2026-12-18 研究，2026-12-20 補充磁碟查表實驗與 Strata 原始碼對照。對象為 Windows 雙 RTX 2080 Ti 22 GiB、Qwen4-35B-A3B UD-Q8_K_XL、單人互動。詳見[本機證據與容量計算](qwen4-workstation.md)和[架構草案](architecture.md)。2026-12-21 已選定 Rust + CUDA。以下外部引擎供研究，正確性、容量與效能仍待實驗驗收。

## 先做哪一件事

依[開工計畫](start-plan.md)先做 Rust Tiny 離線驗檔，再按 [Tiny Qwen4 測試順序](architecture.md#tiny-qwen4-測試順序)跑通小模型。正式 Q8 的 P0 來源與輸入檢查和 E0 準備可以獨立進行，整模雙卡測試須通過[正式模型診斷](design/08-verification.md#z12-正式-q8-從算子到四層)。以下實驗先固定本機 Q8。其餘八組各自重建基準和量測紀錄，按[量化開工順序](start-plan.md#各量化版本的開工順序)進行。

**先驗證同一份 Qwen4 權重在 Rust CPU 和 CUDA 上的結果，再比較放置成本。** 第一版的量測要能說明每張卡放了什麼、等待誰，以及增加上下文或換用 CPU 會付出多少成本。

1. Rust 直接讀原始檔、建立 Qwen4 文字圖、派送專家並提交序列。CUDA 承接已指派的矩陣與專用運算。依[交叉驗證](design/08-verification.md#rust-與-cuda-的交叉驗證)建立獨立基準。外部測量另列，不納入必要依賴。
2. 先測兩卡分層，讓每卡處理自己層內的專家。額外顯存不夠時，依成本比較外移 KV 或 CPU 處理冷專家。專家可以都常駐的情況下，先優化分塊、交接和運算。
3. 把服務的主指標拆成等待時間、首 token 延遲、生成間隔與最大可用長度。對單一使用者，批次吞吐量增加不一定縮短同一輪回答。

## Strata 有哪些值得保留的設計

[Strata 逐模組對照](strata-audit.md)固定 v0.2.35，並與 v0.2.28 的來源樹比較。下表保留歷史設計背景。早期文件用來提出假設，實驗要另外核對當次引擎和模型格式。

| 觀察 | 對 LayerFerry 的決策 |
| --- | --- |
| [v0.2.28 多卡文件](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/MULTI_GPU.md) 說明連續切層、末卡輸出與草稿驗證、按分塊交接。文件不同段落也分別提及完整複本和裁切各卡權重 | 記錄每個 buffer 的來源與擁有者。容量模型預設各層只存一份，須用載入後的分配紀錄驗證。拿 20+20 和本機實際的 21+19 對照 |
| [實驗性輔助卡專家](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/SECOND_GPU.md) 把專家分配給不同運算裝置，每層等待結果合併。[全卡分工](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/SPLIT_ENGINE.md) 則要在層內交換部分和 | 測跨卡同步次數與最慢工作者。先嘗試各卡負責自身層、CPU 補不足的專家，最後才考慮每層跨卡 |
| [專家去重](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/DISJOINT_EXPERT_CACHE.md) 和 [RAM 槽位交換](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/EXCHANGE_ROTATION.md) 處理不同形式的重複資料 | 靜態版分別記錄哪裡保存權重、哪裡計算、何時可回收。動態版再增加移動中的版本與讀取完成事件，防止重複計算及覆寫 |
| [分段釋放顯存](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/VRAM_ELASTIC.md) 允許縮小專家快取。[批次 DMA](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/BATCHED_DMA.md) 也有 API 與來源緩衝限制 | 固定權重與可回收快取分帳。先在請求邊界減少常駐專家，保留單筆拷貝路徑。降低提交次數需用端到端耗時確認收益 |
| [KV 預取](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/KV_PREFETCH.md) 使用獨立傳輸串流。[對話邊界檢查點](https://github.com/Niko1221/Strata/blob/v0.2.28/docs/MESSAGE_BOUNDARY_CACHE.md) 在該版本對分層模式有限制 | 分開測預取與狀態還原。跨卡保存必須確認每一段都在同一 token 位置。若缺少任一段，退回上一個完整檢查點 |
| [Qwen4 後端說明](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/QWEN4_35B.md) 記錄 v0.2.32 的主引擎整合。[v0.2.28 元件解析](https://github.com/Niko1221/Strata/blob/v0.2.28/terminal/strata_control/engine_component.py) 區分元件包名和其中的執行檔 | 報告同時記錄啟動器版本、引擎版本、模型格式、實際參數和服務回報。不能把另一版或另一格式的行為套到目前的 GGUF |

### 把版本差異轉成可驗證的實驗

| 變因 | 保持一致 | 看哪個結果 |
| --- | --- | --- |
| E0 模型入口與實際元件 | 同一組來源、轉換版本、啟動設定，分別檢查全新和沿用設定 | [程式選擇](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/qwen4_family.py#L254-L267)與[套件內容](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/tools/packaging/package_engine.py#L179-L183)要一起看。先記實際入口，版本或資料格式改變時分組。沒有可用的歷史執行檔就只查靜態規則 |
| E1 數值與輸出裁列 | 同一 token 序列、精度、提示分塊和位置 | [合成測例](design/08-verification.md)先驗頭順序、卷積、路由及選區塊。真實 Q8 另比末列與全列的共同 logits、所有持久狀態和各層實際運算列數 |
| E2／E3 主機中轉 | 先固定 UUID 順序、層段、頁面型別與工作量，再單獨換卡序 | [傳輸選擇](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/mgpu/transport_choice.cpp#L20-L55)先驗可用及內容，再測空載與 PLE、KV、專家傳輸同時發生。每個方向記錄兩段完成時間、等待與固定頁峰值 |
| E4 專家分工 | 相同配置上限並重放同一組路由 | 用[派送回執](design/04-experts.md)區分 CPU 實算、GPU 讀主機、搬運後 GPU 計算。先測固定表，再用獨立校準集產生熱度。調校結果另存，不能直接覆寫正在使用的設定 |
| E5 舊頁取回 | 固定實際 KV 編碼、選取結果、R、分塊及專家位置 | 同時記錄主機只存舊頁或完整鏡像、收集選中列或重搬前綴、峰值和裝置等待。若借用專家空間改變運算者就另列對照。見[容量反例](design/05-context.md) |
| E6 服務與恢復 | 同槽數、排隊上限、固定取消點與取樣方式 | 從[提示期間斷線測試](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/test_cancel_in_prefill_10201.py#L1-L15)延伸至交付中、寫入前、裝置逾時。確認下一個請求可前進或實例已隔離，沒有舊輸出 |

原始樣本均保留[建置及設定來源](design/07-runtime.md)。能否重跑、能否對照、能否歸因分開判定。兩個引擎若只能拿到文字和總時間，就只能比較相同輸入條件下的端到端觀察。

## 外部實作的研究用途

| 研究對象 | 適用範圍 | 在本案的用途與界線 |
| --- | --- | --- |
| llama.cpp C API | [b11941 模型實作](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp) 已有 PLE、GDN、門控殘差與 MTP 相關程式。[標頭](https://github.com/ggml-org/llama.cpp/blob/b11941/include/llama.h) 提供明確指定分片的介面 | 查驗張量和運算順序，保留下方歷史失敗。Rust 直接讀兩片並驗自己的詞表，不接入該 API |
| GGML 算子與自訂派送 | [多卡模式](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) 與[服務參數](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) 可建立分層、CPU MoE 和專家快取基線 | 參考量化區塊、路由與快取的失敗模式。LayerFerry 以 Rust 專家表和 CUDA 事件實測，圖重播另驗 |
| KTransformers | [KT-Kernel](https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md) 提供 AVX2、AVX-512、AMX 等不同路徑，亦考量 NUMA | 參考工作池與資料布局。先檢查本機指令集及 Windows 編譯需求，不套用 AMX 結果 |
| ik_llama.cpp | [專案說明](https://github.com/ikawrakow/ik_llama.cpp) 提醒 graph 分工與部分卸載的組合曾有輸出異常回報 | 作為開關 CUDA graph 的回歸測試靈感。無需連結或啟動此外部程式 |
| vLLM、SGLang | [vLLM 混合狀態管理](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) 取各類狀態共同可命中的前綴。[SGLang 檢查點](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx) 討論分叉與區塊保存成本 | 借鑑多輪狀態設計。單機首版不要求部署這兩套服務 |
| NVIDIA CUDA | [Driver API](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/index.html) 和 [cuBLAS](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html) | 選定的 GPU 路徑。依[建置規格](design/07-runtime.md#rust-與-cuda-建置)驗證 Rust 呼叫、預編譯核心、矩陣方向及裝置完成事件 |

### 本機 llama.cpp 的具體相容性風險

- 本機 b11941 的 `llama-server --help` 列出 `--cpu-moe`、`--n-cpu-moe`、`--moe-cache-mib`、`--split-mode`、`--tensor-split`。未列出新版 `--shard`、`--moe-cache-cpu-share` 或 `--moe-cache-fit`。不同選項不保證可以組合使用。
- [該版載入器](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-model-loader.cpp) 在沒有明確清單時會用檔名前綴推導分片。本機 Q8 第一片和共用 PLE 第二片的前綴不同。已用 `llama_model_load_from_splits` 明確傳入原始第一片與 PLE，通過目錄讀取後在詞表階段失敗。另見上游的[顯式額外分片](https://github.com/ggml-org/llama.cpp/blob/master/docs/models.md)。
- 沒有必要先改名、複製一份 20 GiB PLE 或修改 Strata 安裝。若失敗，要分辨是路徑推導、元資料、算子、驅動架構或容量問題。Strata 的 trunk 和 pack 只用於其對應路徑。
- 同一個解碼或運算函式若同時作為候選與參考，只能證明整合一致。自訂算子另需小型獨立 FP32 參考、固定輸入和可比對中間結果。

## 論文提供的假設

下列研究提供實驗方法。硬體、模型、量化與測試負載各異，未將論文的倍數當成這台電腦的預期速度。部分來源為近期預印本，結果尚未在本機重現。

| 研究 | 最值得驗證的假設 | 哪種結果會改變選擇 |
| --- | --- | --- |
| [Myla](https://arxiv.org/html/2612.13878v1) | 測過 RTX 2080 Ti 11 GiB 搭 Xeon Silver 4216。逐步生成可固定專家，提示處理則依重用率選 CPU 計算或傳至 GPU | 本機為雙 22 GiB 且模型不同。若相同專家在一塊內命中次數不足以攤平搬運，就保持 CPU 本地計算 |
| [Fiddler](https://arxiv.org/abs/2402.07033) 與 [HybriMoE](https://arxiv.org/abs/2504.05897) | 各層負載與等待時間會改變 CPU、GPU 分工的最佳比例。可依序試靜態分配、層內平衡、預取 | 若新增排程和同步比省下的時間大，關閉動態策略 |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) | 追蹤曾被啟動的專家，有機會比均勻放置更有效 | 若校準只對原任務有用，保留均勻配置或按工作類型選取，避免整體退化 |
| [AdaOffload](https://arxiv.org/html/2611.10219v1) | 多 GPU 加 CPU 的分工要同時考慮 NUMA、裝置負載和執行階段 | 若跨卡派送的尾端等待過大，只允許各卡與 CPU 合作 |
| [Apto](https://arxiv.org/html/2611.01859v1) | 共享電腦上的背景工作會改變 CPU 能完成的工作量。兩端取件可因應不穩定負載 | 若獨占時快、桌面繁忙時變慢，先做工作池限額和背壓，再測動態取件。先不做重複競跑 |
| [MoE-Lightning](https://arxiv.org/abs/2411.11217) 與 [SARATHI](https://arxiv.org/abs/2308.16369) | 分頁搬運和分塊 prefill 能增加重疊機會 | 分開報告單人首字與批次吞吐。吞吐增加但首字變慢時，分成不同服務設定 |
| [ATSInfer](https://arxiv.org/abs/2607.10183) 與 [HOBBIT](https://arxiv.org/abs/2411.01433) | 張量級放置可提供更細的控制。混合精度會另行改變數值 | 前者等專家粒度不足再測。後者列為獨立品質實驗，不納入相同 Q8 權重的效能比較 |
| [Qwen4 單 H100 研究](https://arxiv.org/html/2612.17856v1) | 同一模型的 MTP 收益依後端、提示與併發改變。固定長度和真實對話可能有不同排序 | 在本機按工作負載比較 MTP 關閉與不同草稿長度。H100 的速度不作驗收值 |

### 調度規則如何得到

以每層、每個 prefill 分塊為單位，記錄每個專家收到幾列輸入。對未常駐 GPU 的專家 e，令 n 為這次收到的列數。首輪測 n = 1、2、4、8、16、32、64、128，取實際出現的區間加密。

| 候選路徑 | 量測項目 |
| --- | --- |
| 主記憶體權重交給 CPU | 排隊、輸入傳回、CPU 核心運算、加權結果上傳與等待 |
| 上傳該專家後交給 GPU | 空間回收、上傳 3.1875 MiB、運算、等待、可能驅逐其他熱門專家的後續成本 |
| GPU 已常駐 | 派送、運算、歸併與等待，權重無需再次傳輸 |

先比較兩條路徑的獨立時間，找出上傳後計算開始較快的列數。再以整層時間複核，因為多個專家會爭用相同頻寬。若分支同時開始且可完全重疊，層耗時約為路由時間加最慢分支時間再加合併時間。實際有相依性時以事件時間線為準。

**避免只看快取命中率。** 例如每層 8 個路由專家，若每次選取都獨立且 GPU 命中機率皆為 90%，整層至少一次未命中機率為 1 − 0.9⁸ ≈ 57%。真實路由有相關性，應直接統計觸發 CPU 的層比例、每層等待與尾延遲。

## 實驗順序與驗收證據

實驗代號只供追蹤。首輪依序做 E0 至 E3。E4 之後依容量和量測結果選擇，不同輪次只改一項主要變因。執行前依[十五項複查決策](architecture.md#十五項複查決策)核對適用的驗收。

| 代號 | 對照與操作 | 必須留下的證據 |
| --- | --- | --- |
| E0 身分與支援 | 固定原始兩片、模板、詞表、Rust 建置、CUDA 核心、驅動和編譯目標。關閉 MTP、影像、前綴重用與額外代理處理 | 完整檔案雜湊、詞表載入、[歷史長度與能力範圍](design/07-runtime.md#n06-歷史長度與能力範圍)、[候選同分與計畫識別](design/03-placement.md#n09-候選同分與計畫識別)、載入失敗位置、輸入 token 序列一致性。不能關閉的功能另分組 |
| E1 正確性 | 先核對[真實權重的算子參考](design/08-verification.md#f08-真實權重的算子參考)。固定[跨裝置的精度邊界](design/04-experts.md#n03-跨裝置的精度邊界)和[重放與取樣的提交規則](design/01-modules.md#n05-重放與取樣的提交規則)。短序列、2047–2053、4095–4097，在同一 token 前綴比較整段、分塊與逐步重放 | 各層誤差、路由 ID 與權重、QSA 選取、GDN 與 PLE 歷史、首個分歧位置與 FP32 KV 對照。不能只比較生成文字 |
| E2 硬體成本 | 依[非對稱傳輸路徑](design/07-runtime.md#f12-非對稱傳輸路徑)量兩方向固定頁傳輸、兩段中轉及重疊。分開測小向量、單專家、分塊殘差。CPU 從單封裝實體核心測到跨群組 | 有效頻寬、小資料延遲、CPU 記憶體流量、等待、熱機後時脈與溫度。記錄最壞方向。另測取消與槽回收 |
| E3 基準 | 同模型的單卡加 CPU、20+20、21+19。兩卡順序互換。LayerFerry 雙卡先按[4,096+128 共用案例](design/01-modules.md#f05-雙卡基準與通過條件)分別跑重放、合成診斷和[自然滿長案例](design/01-modules.md#n02-自然輸入與滿長驗收)，再 32K、128K。依[輸出位置與診斷預算](design/03-placement.md#n08-輸出位置與診斷預算)在每個切點比較 256 至 4096 分塊 | 各卡峰值、實際層分配、分塊交接、首字、逐 token 間隔、兩卡重疊率。單卡全常駐不可能時註明容量不足 |
| E4 專家 | 按[各段原始路由權重](design/04-experts.md#f06-專家容量與三裝置證據)分別測 100% 對照和 75%、50% 混合。先均勻、再靜態熱度，最後才測動態派送與跨卡輔助 | 同一容量、輸入及轉型位置下的路由覆蓋、CPU 參與層數、上傳 bytes、等待、跨任務退化。無法配置的組合保留失敗原因 |
| E5 長上下文 | 32K 至 1M，加入 256K。依[KV 編碼的品質對照](design/08-verification.md#n07-kv-編碼的品質對照)另測編碼。比較放置時對比完整 KV、32K 常駐與較大常駐窗口。固定相同 KV 精度、專家清單和算子，見[長文同長度對照](design/03-placement.md#f14-長文同長度對照) | 記錄實際填充長度、頁面存取、外移量、最大可用長度及任務得分。保留輸出空間，1M 上限內不能再額外加 128 |
| E6 草稿與服務 | MTP 關閉、草稿長度 1/2/3（P4 後獨立選配），分離單槽與多槽，測取消、編輯、分叉、長短請求混合 | 依[精確命中後取樣](design/05-context.md#f15-精確命中後取樣)、[草稿驗證與狀態對齊](design/05-context.md#n12-草稿驗證與狀態對齊)及[合批的故障範圍](design/07-runtime.md#f18-合批的故障範圍)驗證接受數、每提交 token 成本、拒絕後狀態、排隊與尾延遲。更換草稿權重須獨立報告 |

**E0 外部對照的歷史失敗。** [本機 b11941 詞表探測](design/02-gguf.md#本機-b11941-詞表探測)分開記錄檔名推導錯誤與明確清單後的詞表不相容。能從 GGUF 離線重建 ID，仍須獨立驗證 Rust 建置能載入模型、處理原文和產生 logits，聊天模板另外核發能力。此建置沒有 E3 成績。

### 不同量化版本如何沿用實驗

2026-12-21 依 [Unsloth 的固定發行目錄](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)及[共用表說明](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/README.md)整理[八組目錄資料](qwen4-quantizations.csv)。每組用實際張量目錄算容量。[詞表、模板和架構鍵](design/02-gguf.md#固定輸入識別的重算方式)均與本機 Q8 相同。只取元資料和目錄區間，不以網路端的整檔摘要代替本機驗證。取得完整原片後依 [Q02](design/02-gguf.md#q02-分片與量化區塊)重查。

- **E0、E1。** 固定 profile、兩片摘要和輸入設定。以 [Q08](design/08-verification.md#q08-分級驗收與數值對照)驗同版解碼和計算。不同版本間獨立報告保留集品質。保持同一個雙卡切點和 KV，記錄差異是否同時涉及詞嵌入、共享專家、注意力、輸出頭或第二片。缺少相同基礎權重的證明時，不將差異歸因於某一位寬。
- **E2、E3。** 每組重驗磁碟表和 20+20。另以 [Q03](design/03-placement.md#q03-混合精度容量帳) 的靜態切點挑選比較項，同一切點不重跑成兩個樣本。報告原始權重、解碼暫存、各池峰值、實際 I/O、首字及每 token 間隔。列快取先固定列數，再以相同 bytes 上限重算可容納的四路組數，兩輪分開。權重少不直接推論吞吐量高。
- **E4–E6。** 按 [Q04](design/04-experts.md#q04-混合投影與解碼派送) 以原始 bytes 核對專家比例。後續 KV 外移、長文、草稿和服務按版本單獨核發。草稿仍停用的發行組不進入 MTP 實驗。

### E2 補充實驗，Qwen4 n-gram 表的存取方式

依[第 06 章](design/06-model-placement.md)先驗證來源、列內容、解碼值和消費層。固定同一份原始 Q8、切點、專家分配、KV、實際 token ID 及運算型別。直接讀、一般定位讀取、只讀映射與預載整表分組測量。Rust 磁碟組若意外配置或映射整表，即判該組失敗。

1. 先測單步 16 列與 512-token 提示，逐項改動列快取容量（0、65,536、262,144 列）、在途讀取數（1、8、32）及預取（0、1 塊）。逐 token 與整批比較去重效果。依[讀取粒度與快取順序](design/06-model-placement.md#f10-讀取粒度與快取順序)排除單槽強制預取。每個快取容量為五個合法配對、共 15 組，另測無效設定。各組固定相同檔案驗證流程。
2. 分列已驗檔、應用快取清空、應用快取預熱與作業系統檔案快取狀態。未證明冷快取時標為未知。不可為建立冷快取移除其他程序的工作集。
3. 在繁中、程式碼和長文保留集記錄查表邏輯 bytes、實際讀取要求及完成 bytes、列命中、去重、排隊、消費層等待、GPU 傳輸和記憶體峰值。若有儲存裝置量測，列出磁碟類型與同時負載。讀取 API 的完成量不能代替實體媒體流量。
4. 與 RAM 參考核對 PLE 向量、狀態和 logits。容量不足不跑該組。通過後再比較首 token、生成延遲與 RAM 差額，說明工作集是否穩定，時間差是否來自檔案驗證、缺頁、查表或 GPU 等待。

5. 依[取消與讀取槽回收](design/06-model-placement.md#n04-取消與讀取槽回收)交錯最後讀者取消、原生完成和取消返回，追蹤地址能否重用。按[預取升級與故障歸屬](design/06-model-placement.md#n10-預取升級與故障歸屬)記錄每位讀者的升級時間、有效進度、期限和最終結果。另驗第二位讀者仍可取回同一列。

### E4 補充實驗，哪些專家確實需要讀取

先用[非等權測例](design/04-experts.md)驗證派送和合併，再重放真實路由。每輪只改一個條件。固定 CPU 常駐作為對照，另測[磁碟冷專家](design/06-model-placement.md)僅按需讀取、合併重複需求，最後才加預測。兩列涉及同一位專家時，除了核對兩份結果，也要核對只取得一份權重。若分成不同批次或發生淘汰，按真實次數計費。

記錄每次預測的生成時刻、發送時刻、路由確認、需求轉正、讀取完成、算子開始及最後讀者結束。統計預測覆蓋、就緒覆蓋、錯誤預取量、路由後等待、佇列互相影響及下一步生成延遲。每組固定總 RAM、固定頁和顯存限額。不能拿 HY4 或 Inkling2 的冷儲存程式，直接作為 Qwen4 的機能或效能證據。

### 正確性與長文測試

- 用獨立小型參考測 GDN 遞推、QSA 選擇、四路殘差、共享專家與 PLE。QSA 的預算是 512 個四位置區塊。參考 [Strata 選取測試](https://github.com/Niko1221/Strata/blob/v0.2.28/engine/src/kernels/qsa_parity.cpp) 覆蓋尾塊、同分和 2051 附近的轉折。同分時另報邊界分差，避免把浮點近似與錯路由混為一談。
- [PagedAttention](https://arxiv.org/abs/2309.06180) 處理分頁與共享，GDN 和 PLE 還要另存狀態。依[對話狀態結構](https://github.com/Niko1221/Strata/blob/v0.2.28/engine/src/core/conversation_state.cpp) 檢查歷史、位置和索引。保存前後用相同 suffix 重放並比對 logits。按[運算版本與交付進度](design/05-context.md#n01-運算版本與交付進度)核對版本，另依[快照後的進度與續傳](design/05-context.md#n13-快照後的進度與續傳)分開驗模型追趕與舊資料重送。前綴鍵包含模型版本、量化、實際 token、位置設定與任何多模態輸入識別。
- 使用 [RULER 論文](https://arxiv.org/abs/2404.06654) 和[題型定義](https://github.com/NVIDIA/RULER/blob/main/README.md) 的多項檢索、多跳、聚合概念，自建固定答案的繁中長文與跨檔程式碼題，埋入開頭、中段、結尾。按長度分別公布成績，自建題不能標為正式 RULER 分數。
- 草稿驗證參考[投機解碼原理](https://arxiv.org/abs/2211.17192)。先驗證貪婪解碼拒絕後的完整狀態，再用抽樣分布檢查隨機模式。不同抽樣流程即使分布一致，也可能產生不同字串。

- E6 從[接收與入槽的原子操作](design/07-runtime.md#n14-接收與入槽的原子操作)測到[串流寫入與慢讀恢復](design/07-runtime.md#n15-串流寫入與慢讀恢復)。在入槽前後取消、阻塞第一筆實體寫入、解除慢讀、斷線重送，再以[末筆輸出與尾段處理](design/02-gguf.md#n11-末筆輸出與尾段處理)檢查尾段、確認及去重。其他槽的輸出也要驗證。

### 測量協定

1. 固定繁中問答、程式碼、長文件三組工作負載，按文件或專案分開校準集和保留集。每組使用同一份已切詞輸入。合成 token 可測算子、固定工作量、停止和自由解碼行為。自然滿長條件、實際路由分布與使用者速度評分均用預先固定的自然案例。
2. 將固定 token 重放與實際自由生成分組。前者固定輸入 ID 並保留每列真實決策，後者反映使用體驗。使用 Strata 時直接從本機服務取得基準，分開記錄啟動器、代理和引擎延遲。冷啟動、已載入、前綴命中分開報告。
3. 先預熱兩次，每組至少五對交錯測量，保存個別樣本、中位數與範圍。依[配對比較與採用門檻](design/08-verification.md#f13-配對比較與採用門檻)預先固定樣本、失敗處理和追加配對條件。五個請求不足以估計穩定的請求級 p95。可參考 [llama-bench 的個別樣本輸出](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)。
4. 使用者首字延遲從提交到收到第一個可見字元，另記排隊、引擎首 token、思考及輸出緩衝時間。只有停止符或結束前沒有可見內容時首字時間留空。平均取樣間隔為（末次取樣時間 − 首次取樣時間）÷（取樣數 − 1）。單 token 樣本不算間隔。分開報告 batch throughput、每請求速度與接受的草稿數。
5. 首輪以數值、任務品質及預算為前提。同一組完整配對分取基準與候選的中位數，再以精確比值判定。距門檻一個百分點內含等號，追加 15 對一次，合併計算配對區間。使用者首字延遲改善至少 10%，平均取樣間隔退化不超過 5%。未達雙指標要求時，容量收益與速度代價仍可另列。這是提案，沒有 LayerFerry 實測成績。
