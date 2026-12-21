# 02　Qwen4 MoE 權重載入與文字輸入

[模組契約](01-modules.md) · [記憶體配置](03-placement.md) · [本機檔案調查](../qwen4-workstation.md)

`src/model/` 規劃支援 Qwen4 MoE 的兩種來源。Tiny 以 `tiny-qwen4-v1` 和固定 ID 測試。正式 Qwen4-35B-A3B 以兩片 GGUF 搭配明列的量化版本，保留 `qwen4-35b-a3b-ud-q8` 為第一個基準。Rust 把幾何與每個張量的編碼存入 `ModelSpec` 內的 `Qwen4Spec`，驗證及規劃通過後才交給同一份 `Qwen4Graph`。檔名不決定精度。內容、容量及執行能力分別驗證。

**[v0.1.0 實作範圍](../tiny-cpu.md)。** `ModelReader` 已核對 Tiny 的固定三檔、完整摘要、物理區間、來源帳和模型識別。只有 `VerifiedModel` 能交付文字圖的權重。`--models-root` 選根，`--model-dir` 直指一個 Tiny 目錄。多版本索引、正式分詞及 GGUF 將另行開發。

**解析邊界。** 先讀固定長度欄位，再用 `checked_add`、`checked_mul` 與受檢查的整數轉換計算範圍。檔案位置維持 u64，只有有界讀取區段才換成 usize。逐欄解小端，不能把磁碟 bytes 強轉為 Rust 結構或借用可變讀取緩衝。JSON 用 [Serde 的 MapAccess](https://serde.rs/deserialize-map.html) 在每層物件追蹤已解碼鍵，先拒絕重複，再建立有型別的設定。區分可略過的上游元資料與必驗欄位。所有產品清單拒絕未知欄位。

## Tiny Qwen4 來源與張量驗證

[回到 Tiny 測試順序](../architecture.md#tiny-qwen4-測試順序)

**T00 固定來源。** [tiny-random/qwen4-moe](https://huggingface.co/tiny-random/qwen4-moe) 是隨機初始化的測試權重。固定 [63b032856688b3841b0d968ef6ff6a2fab6c48dc](https://huggingface.co/tiny-random/qwen4-moe/tree/63b032856688b3841b0d968ef6ff6a2fab6c48dc)。2026-12-20 以 Python 唯讀取得下列原始 bytes，兩次核對完整 SHA-256。未執行上游程式碼。預設讀取專案根的 `models/Tiny-Qwen4/`，也可依 S02 指定本機外部來源，固定 ID 路徑只需要這三檔。

| 有序角色與相對檔名 | bytes | SHA-256 |
| --- | ---: | --- |
| 結構 `config.json` | 3,254 | `d864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81` |
| 生成預設 `generation_config.json` | 201 | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |
| 權重 `model.safetensors` | 10,944,512 | `0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f` |

1. 依 F07 保持同一檔案租約。另走測試用 Safetensors 讀取器，前 8 bytes 是小端表頭長度 52,592，資料起點 52,600。先驗剩餘長度與目錄上限，再解析 UTF-8 JSON，拒絕重複鍵。排除 `__metadata__` 後有 398 個張量，395 BF16、3 I64。相對資料起點的半開區間按起點排序，逐一核對形狀乘型別寬度、完整覆蓋 10,891,912 bytes，零重疊、零缺口。來源按鍵前綴分為 language_model 333、lm_head 1、visual 33、mtp 31。文字層 0–7 各有 24 個張量，第 1 層另有 137 個。34 份正規化參數屬文字主幹。L1–L5 注入錯摘要、截斷、錯軸、缺一個 shard、重複索引，錯誤不得進入載入。
2. 驗 `Qwen4MoeForConditionalGeneration` 與 text_config 的 `qwen4_moe_text`。八層依序兩輪 GDN、GDN、GDN、QSA。hidden=8，HC 四路、rank=4，詞表 248,320，嵌入與輸出頭不共用。GDN 的 K/V 頭 4/8、每頭 32、卷積寬 4。QSA 的 Q/KV 頭 16/2、每頭 64，旋轉前 16 維，mrope_section=[3,3,2]。索引四個查詢頭、一個鍵頭、寬 128、壓縮 4、預算 2,048。每層 32 選 8，另有一個共享專家，中間寬度均為 128。
3. `ple_layer_ids=[2]` 在此檔對應零起算 `model.language_model.layers.1.ple`。驗第 06 章表及三個 I64 向量。text_config 的 EOS 248044 用於查表，生成清單的兩個停止 ID 依第 01 章。保留 vision、mtp 清單，停用時若載入仍列成本。巢狀 mtp.layer_types 與 mtp_layer_types 分別寫 full_attention 與 indexed_attention，須以候選建置的實際圖、索引權重和事件另驗，不能據名稱推定通過。
4. 完整來源以三個有序角色及 Tiny 固定 ID 契約建立獨立 model_id。X04 輸入識別在此用固定 ID 規則與生成覆寫的摘要，模板、分詞器明記不適用。Tiny 直接讀 Safetensors，首版無須轉 GGUF。可逆重排先逐元素還原，語意轉換依 Z01–Z03 比有效值，量化依 Y11 對照同編碼，再比 logits。L6 的正式 Q8 聊天與模板另驗。

### T00 識別碼對照

**L1–L5、M3。** [398 筆張量清單](../tiny-qwen4-tensors.csv)由上述版本的原檔產生。2026-12-21 重新讀取並核對每一筆。依實體起點遞增，`start_byte,end_byte` 是含表頭的檔案絕對半開區間，`shape` 按原軸序以 x 分隔，`layer` 僅填文字層索引。每筆 SHA-256 取原始區間，重複內容亦保留各自來源鍵。text、vision、mtp 分別為 9,860,312、761,488、270,112 bytes。表內無權重。檢查器須從三檔自行建帳，再與已固定摘要的清單比對。不可拿清單的位移來讀檔後自證一致。

`transform` 表示文字基準下的主要處理。`expand_fp32`、`keep_i64` 依 Y06，`one_plus_gamma`、`direct_gamma` 和 `neg_exp` 依 Z01、Z03。`split_gate_up`、`expert_down` 先按專家切片再展開，`lookup_bf16` 只展開取出的列，`inactive` 僅驗原件。頭順序另依 Z02。T00 僅產生描述，執行時的指標與實際成本待 T02 驗證。

以下採 [X04](03-placement.md#x04-計畫子欄位與編碼向量) 的 N09 編碼。H 表示先編碼再取 SHA-256，各摘要作為下一層輸入時一律使用 32 個原始 bytes。CSV 取含欄名及最末換行的 ASCII，僅將 CRLF 轉為 LF，拒絕 BOM、孤立 CR、空列與多餘空白，直接對 bytes 取摘要。模型三檔一律使用原始 bytes。

1. `settings=H(["tiny-qwen4-v1","fixed_ids","greedy-lowest-id",[248044,248046],248044,false,false])`。停止清單按數值遞增，其後是歷史分隔 ID、自動 BOS 和媒體開關。測例 ID、重放、停止注入與分塊另綁測試清單。
2. `input=H([settings,null,null,null,false])`。固定 ID 不渲染模板、不分詞、不解析特殊字串。
3. `arch=H(["qwen4_moe_text","tiny-map-v1",config_sha,CSV])`。版本鎖定本節及 Y06 的文字映射。啟用草稿、改為模板輸入或更改映射規則時建立新識別。
4. `files=[["config",config_sha],["generation",generation_sha],["weights",weights_sha]]`。`model_id=H([files,input,arch])`。更換來源路徑後應相同，換序、變更任一有效設定或清單內容必須被拒或產生其他識別。

| 對照項 | 取摘要前 bytes | SHA-256 |
| --- | ---: | --- |
| CSV | 69,626 | `8ab6dc1eb8ac6b3cc2b2fd7f95b88b3a40eb24a8c73782d9f2b4a8f8dd5dc275` |
| settings | 170 | `95314c9b54828c569f0678533d30c21ead5421702deba0304dac436e47d675a8` |
| input | 95 | `6f048ff5530d0a63dff1dfc332a645f993a1da3a4b957007d4c96a70f5f5bc3b` |
| arch | 142 | `97853ac7dcfdc72c72b8d55d75996530902f77b558b2dc08a6c3ea467f26a465` |
| model_id | 340 | `74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805` |

#### T00 小檔與拒絕測例

無模型時先測共用讀取層。合成檔開頭為 u64 小端 64，接以下 58 個 ASCII bytes，再補 6 個空格。資料為小端 BF16 的 `[0,1,−2,3,4,5]`，十六進位 `0000803f00c040408040a040`。

```text
{"x":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}
```

整檔 84 bytes，資料為 [72,84)，SHA-256 分別為 `242459fb73255f67499f6dd511f53ad94dc892179faa54bb9de0285314b033c9` 與 `29ae0068bf4492cc6538b64ac925ee19a2d10e7ae065b1f22a37f0d3215a91a9`。2026-12-21 在記憶體以 safetensors 0.8.0 解出單一 [2,3] BF16。此檔只驗解析及雜湊，不能通過 Tiny 模型檢查。

| 階段 | 每次獨立修改一處 | 預期首因 |
| --- | --- | --- |
| 清單 | 重複 scope、未知欄、嘗試覆寫預期摘要 | INPUT/OPTION_CONFLICT，未開模型檔 |
| 開檔 | 來源解析到指定根目錄之外或角色指向同一檔案 | MODEL/SHARD_MISMATCH |
| 目錄 | 讀到不足 8 bytes 的開頭、非法 UTF-8、重複鍵，包括解碼後相同的鍵 | MODEL/INVALID_HEADER |
| 預算 | 表頭宣告 2⁶⁴−1，或可表示但超出設定上限 | MODEL/LIMIT_EXCEEDED，分配前拒絕 |
| 區間 | 末端截短、內部缺口或重疊、軸長乘積溢位 | MODEL/INVALID_RANGE，附鍵、範圍或出錯的運算 |
| 模型映射 | 對調不等長的軸但保留元素數，或缺 shard_10、錯把字串序當數字序 | MODEL/SHARD_MISMATCH，列第一個不同鍵或視圖 |
| 內容 | 同長同形狀但修改資料，把合成檔最後一個 byte 改為零 | MODEL/DIGEST_MISMATCH，分開記整檔與張量摘要 |
| 讀取中 | 租約檔案身分改變，或已確認有效的區間實際短讀 | 分別為 MODEL/SOURCE_CHANGED、IO/SHORT_READ，撤銷相依候選 |
| 收尾 | 使用者取消、寫出中斷、完成之後竄改輸出 | 分別驗排空、未發布及證據失效，依第 07 章判定 |

先驗能否取得長度欄位，再驗上限、剩餘長度、JSON、區間、語意、摘要。測單一失敗時其餘前置保持有效，例如缺分塊的合成目錄要重排資料區。唯讀租約若已擋下換檔，保留拒絕事件，另以測試替身模擬失去租約。缺外部檔與注入錯檔分案。

### Y06 從來源到執行張量

**L1–L5、M3。** T00 先產生 398 筆來源帳。T02 從 Rust 建立的 Safetensors 視圖取得 CPU 算子輸入。T03 起沿用同一份描述，另核對實際 CUDA 布局。每筆記角色、完整鍵、來源半開區間、型別、形狀、步幅、邏輯視圖、目標順序、轉換、計算者與配置編號。每個來源 byte 必須有歸屬，未啟用的 vision、mtp 明列跳過。檢查別名與複製，任何啟用鍵漏載、隨機補值或載入警告未解釋即中止。

1. 驗檔後只建描述。預算通過才按層讀取，BF16 位元放入 FP32 高 16 位，低位補零。I64 保留。記錄來源、暫存和目的同時存活區間，套用下列語意轉換前核對展開值轉回 BF16 的位元，轉換結果另驗。參考環境另依第 07 章 Y12 建立。
2. 連續矩陣以來源 [out,in] 最後一軸連續，`y[o]=Σ W[o,i]x[i]`。對照 GGUF 的 ne=[in,out] 時原順序已相同。Rust 視圖同帶軸序及 byte 步幅，傳給 cuBLAS 時依第 04 章解讀。若核心要求打包，保存正反索引，解包後逐元素比原值。用非對稱矩陣、單位向量及首末輸出檢查。
3. 第 04 章每位專家的 gate/up 各 2,048 bytes、down 2,048 bytes。來源 gate_up 內 e 的起點為 4,096e，up 再加 2,048，down 在獨立張量內從 2,048e 起。先切再轉，按目標步幅重算。驗 e=0、15、16、23、24、31 及全部切片覆蓋。PLE 由第 06 章另行供應。上游先將 [qwen4_moe_text 對應到 qwen4_exp_text](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py#L120)，其[合併操作](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py#L2752-L2762)會在 CPU 串接分塊，只能作 RAM 參考。
4. Y07 逐算子輸入從已核對的邏輯視圖取得。依次注入重複轉置、gate/up 對調、錯誤 BF16 步幅及字串排序，要求在映射或內容比對失敗。已通過載入者另在計算時注入，以區分首差。

### Z01 正規化權重

**L5、V2、V3。** Y06 先記錄原始位元，再按完整張量角色建立執行視圖。每個視圖帶 `source_format, source_key, semantic, transform, compute_dtype, layout_id`，寫入布局及建置識別。別名引用已轉換視圖，不得重做。來源不明、缺規則、二次套用或角色與形狀不符都拒絕。不能靠接近 0 或 1 來猜格式。

| 文字權重 | 原生 Tiny → FP32 有效係數 | 分組 |
| --- | --- | --- |
| 每層兩個 HC、末端 HC、PLE 的 key/query/conv | 17+3 份，`γ=1+w` | 各路 8 維獨立求均方 |
| 兩層 QSA 的 Q/K、索引 Q/K | 8 份，`γ=1+w` | 每頭 64、索引每頭 128 |
| 六層 linear_attn.norm | 6 份，`γ=w`，依 `output_gate_type=sigmoid` 乘 sigmoid(z) | 每個 V 頭 32 維 |
| 已確認的正式 GGUF | 直接使用檔案 gamma | 沿用 F08 的實際維度 |

每組 `N(x)=γ⊙x / sqrt(mean(x²)+ε)`，Tiny ε=1e−6。核對[兩類正規化](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L75-L115)、[轉換器共用規則](https://github.com/ggml-org/llama.cpp/blob/b11941/conversion/qwen.py#L402-L414)及[PLE 與索引例外](https://github.com/ggml-org/llama.cpp/blob/b11941/conversion/qwen4exp.py#L158-L174)。本次唯讀核對固定 Tiny 的 28 份一般權重全 0，6 份門控全 1。以全 1 輸入驗一般輸出約 0.9999995、門控 z=0 約 0.49999975。再以非均勻四路和人工 w=−0.5、0.25 抓跨組計算、漏加與重複加。

### Z02 GDN 頭的順序

以原生 V 頭 h 為邏輯欄，K 為 Q/K 頭數，r=V 頭數除以 K，必須整除。原生 Q/K 頭為 `floor(h/r)`，見[分塊](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L269-L289)及[逐列](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L395-L412)。若轉成 [GGML 交錯布局](https://github.com/ggml-org/llama.cpp/blob/b11941/conversion/qwen.py#L602-L655)，實體頭 `p=(h mod r)×K+floor(h/r)`，反查 `h=(p mod K)×r+floor(p/K)`，故該布局才用 `p mod K` 取 Q/K。Tiny 的 K=4、r=2，實體 0–7 依序放邏輯 0、2、4、6、1、3、5、7。原生 T02 不置換。正式 Q8 依已驗檔案布局讀取，不重排第二次。

同一置換涵蓋 QKV 的 V 段、卷積 V 通道、z、β、α、A_log、dt_bias、循環狀態頭及輸出投影的輸入欄。Q/K 段和各頭共用的一維 norm 不移。用頭號及不同通道值標記，逐項驗正反映射、輸出點積與跨票狀態。只漏換一個 out 欄或 β 頭必須抓到。換布局的快照須顯式逆轉並重驗，否則重放。

### Z03 衰減參數

原生 `A_log` 以 FP32 轉成 `a=−exp(A_log)`，保留原始 dt_bias。已轉好的 `ssm_a` 直接當 a，禁止再取指數。見[原生閘門](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L547-L559)與[GGUF 消費端](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp#L1140-L1160)。Z02 的偏置和 a 必須同頭。依第 05 章比對衰減與累積狀態。這些是各格式的運算契約，[b11941 的註冊名稱](https://github.com/ggml-org/llama.cpp/blob/b11941/conversion/qwen4exp.py#L16-L28)與 Tiny 類別不同，不能據此推定轉換器已支援 Tiny，也不推定現有 GGUF 的製作版本。

### Y11 量化過渡

**L5、D4、V2、V3。** 固定同一份原始資料與第 01 章輸入，依序驗 BF16 原值讀回、FP32 展開與全圖、獨立 Q8_0 區塊、混合 Tiny。正式 Q8 的獨立算子、單層與四層依 Z12，通過後才進 P2。其餘量化依 [Q08](08-verification.md#q08-分級驗收與數值對照)另驗，不能用 Y11 替代。原值對照用 BF16 儲存、讀出後 FP32 計算，原生 BF16 核心另列能力。轉換後必須建立新布局和來源關聯，不沿用原計畫。

- 依 [GGML 參考量化](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L276-L298)沿連續內軸每 32 值一塊，34 bytes。FP32 算 d=max(abs(x))/127，非零時乘其倒數再按 roundf 取整，另存小端 FP16 d 與 32 個有號碼。零塊全零。拒絕非有限值，非零比例下溢或溢位依 Z08 處置。驗全零、±127、±0.5、相鄰不同尺度、短一 byte 及內軸 31。此格式與 KV 的 N07 分開。
- 首組只量化八層路由專家 down [32,8,128]，共 8,192 塊，524,288 BF16 bytes 變 278,528 bytes。每位 1,088 bytes。內軸 8 的 gate_up、嵌入和輸出頭不准跨列湊塊。其餘仍用 FP32 基線。先驗碼字、比例與還原矩陣，再比獨立解碼的同編碼算子與全圖。與原始 FP32 的差異另列，不能據此要求兩種編碼生成相同 ID。
- 本機正式 Q8 另用第 08 章 Z12 的 Q8-A 到 Q8-E。第 0 層 F08 與第 20 層 N03 保留獨立算子對照，單層和連續四層另驗。不得從 Tiny 比例推估正式成本。

Tiny 的 Q8_0 衍生資料由 [K08 混合量化的來源與布局](04-experts.md#k08-混合量化的來源與布局) 指定兩條計算路徑和固定布局摘要，限定在測試程序內。輸入仍是原始三檔，`model_id` 不加入這份衍生碼字。

### Z08 量化邊界與固定對照

**L5、B3、V2。** 逐塊先驗來源有限性、FP32 比例與倒數、乘積、碼字，最後驗實際存下的 FP16 比例及還原值。零塊標準輸出為 34 個零 bytes。對非零塊，d 或儲存比例變零、倒數或儲存比例非有限、碼字超出 −127…127 時，停止自製轉換，回報張量、層、專家、列、塊與第一個異常值。正的次正規比例須能精確保留位元，會沖零的核心不得用於該布局。

- 格式參考照固定程式計算並保留異常觀察。最大值 1e−6 的塊，d 約 7.87e−9，儲存後為 0，即使碼字為 127 仍還原成 0。另測最大值 127×2⁻²⁴、127×65504、127×65536 及正負半整數。其中 127×65536 使 FP16 比例溢位，不得交給核心。已有 Q8_0 GGUF 僅驗實際內容，不臆測原值。零比例配非零碼字單列為可疑，受控嚴格路徑拒絕，外部對照差異另報。
- Y11 固定量化組禁止靜默退回。另開混合布局實驗才可將整個受影響的專家 down 保留 FP32，須證明執行器支援這個切分，否則按可切分的整層或更大單位重算。新計畫從預算複查開始，不計作原組通過。
- 2026-12-21 以固定檔案在 Windows x64 的 Python 3.12.10 分別用 NumPy 2.5.3 與標準函式庫逐值驗算。按層、專家、輸出列、內軸塊遞增，連接小端 FP16 比例與 32 個有號碼。8,192 塊皆無比例歸零，278,528 bytes 的 SHA-256 為 `2c846454d92416e2ee74b4daeabe91311ff12136b5b6671c935df306446bb954`。這是離線對照，未執行 GGML 核心。

以下先給本機 Q8 的完整清單範例，其他正式版本依 Q02 替換來源和編碼。除明列的個別測例外，分片、租約、驗證與預檢規則共用。

## 1. 分片清單

第一個正式 P2 的 GGUF 驗收組合固定為已調查的 Qwen4-35B-A3B UD-Q8_K_XL。以下 JSON 為 S02 的平放範例，兩片和獨立來源清單位於同一目錄。採用模型庫時，路徑改成相對於模型家族目錄，角色、長度與摘要不變。摘要來自[本機完整檔案核對](../qwen4-workstation.md)。換版本時建立新清單，不用舊摘要核對新檔。

```json
{
  "schema": 1,
  "profile": "qwen4-35b-a3b-ud-q8",
  "format": "gguf-v3-le",
  "shards": [
    {
      "role": "backbone_with_nextn",
      "split": 0,
      "path": "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
      "bytes": 40530169952,
      "sha256": "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7"
    },
    {
      "role": "ple",
      "split": 1,
      "path": "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
      "bytes": 21760487616,
      "sha256": "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
    }
  ]
}
```

第二片雖然檔名有 Q6，內容是 Q8_0 共用表。以清單角色、序號、雜湊、實際張量判斷。拒絕重複檔案身分、序號顛倒或遺漏。既無內建配對也沒有有效來源清單時只做探索，列出候選及缺件，不自動改名或補抓。Strata 的 `trunk40`、pack 與 `mtp-rt` 是獨立的衍生物路徑，不能與上述兩片拼成三片模型。

**同名等長的實際反例。** v0.2.35 的[Q8 清單](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/qwen4_family.py#L1678-L1679)和[較早版本](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/qwen4_family.py#L1937-L1945)記錄了同名、同為 40,530,169,952 bytes 的第一片。上表本機版本的摘要以 `fd55f4db` 開頭，新清單則以 `30782cc4` 開頭。兩者可搭配相同的[Q8_0 PLE 表](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/qwen4_family.py#L1801-L1806)。完整識別值見[本機調查](../qwen4-workstation.md)。

L2／L5 先保留舊清單並用測試替身改掉第一片的內容摘要，必須在載入前回報 `DIGEST_MISMATCH`。測例若改用另行登錄的新版規格與清單，仍須重新驗證所有角色並建立新模型身分。僅替換本機清單不會授權新版。即使停用草稿，首版不跨這兩個身分沿用衍生檔、熱度資料、檢查點或校準結論。測例不需要改寫實際分片或下載新權重。

### S02 模型目錄與版本選取

**M1、L1–L6、R1。** 一個模型根可以放多個家族、版本與量化。首輪可選的正式規格只有本機 Q8 與 Q02 的八組候選，按完成的能力逐版開放。Tiny 固定三檔只走測試。新增目錄可被列出，仍須驗證來源、算子及裝置。

#### 規格與實體副本

`src/model/profiles.rs` 中每個 profile 有唯一鍵、適用家族、固定來源修訂或本機基準、格式、標準版本目錄、有序角色、預設檔名、長度、完整摘要、輸入及架構約束。建置測試拒絕重複鍵、標準目錄衝突、缺角色及不完整摘要。相同內容放在另一個目錄可共用 profile。若換了發行修訂且任何必要檔案內容改變，必須使用新鍵，保留舊鍵原有的語意。

#### K16 同標籤的新修訂

現有九個鍵與標準目錄永久保留。第一次登錄的 Q02 版本使用發行標籤推導的鍵，本機 Q8 沿用特例 `qwen4-35b-a3b-ud-q8`。後續同一標籤若必要角色內容有變更，`profiles.rs` 依登錄順序分配不可回收的修訂序號，從 2 起，以無前導零十進位附加 `-r2`、`-r3` 等。發行標籤本身不變，另存可追查的上游修訂、完整有序摘要與登錄序號。建置時同查鍵、家族內標準名稱與大小寫碰撞，衝突需先解決，禁止覆寫舊紀錄。

| 例子 | profile | 標準目錄或明選方式 |
| --- | --- | --- |
| 已登錄的 Q4 M | `qwen4-35b-a3b-ud-q4-k-m` | `UD-Q4_K_M/` |
| 相同內容的另一份 | 同一個原鍵 | `lab-copy/source.json` 明確重述原規格，按 profile 查兩份須報歧義 |
| 示意的新修訂 | `qwen4-35b-a3b-ud-q4-k-m-r2` | `UD-Q4_K_M-r2/`，檔名沿用該修訂原名，不從目錄反推雜湊 |

只有完成新登錄才能辨識修訂。單純改名、改清單或增設 `-r2` 目錄都不授權新版。舊鍵配新內容必須拒絕，新舊明選可獨立驗證。因副本增加產生的歧義只影響對應鍵。用上節本機 Q8 同名等長的兩個摘要測這條規則，不表示第二份已納入首批支援。

| 要回答的問題 | 使用的欄位 | 不能據此推論 |
| --- | --- | --- |
| 本機找到哪份資料 | 根位置、`entry` 或獨立清單 | 目錄存在不保證檔案完整 |
| 這份資料應符合哪組限制 | `profile`、角色及預期摘要 | 同一規格可能有多份實體副本 |
| 這次實際驗過什麼 | F07 的 `inspection_id` 和 `model_id` | 檔頭相同不能證明內容相同 |
| 哪個實例能服務這張票 | 啟動後的 `instance_id`、`plan_id` 和完整 RequestKey | 歷史成功紀錄不授權另一個實例 |

#### 根目錄與來源優先序

| 入口 | 綁定方式 | 邊界 |
| --- | --- | --- |
| 一般模型庫 | `--models-root` 指定的本機絕對路徑優先，次為正式組態 `models_root`，最後為 `P/models`。選定值稱為 R | 每次只用一個 R。外部例為 `D:/Models`。明確位置缺失就報錯，不合併根目錄、不退回預設 |
| Tiny 測試 | 獨立 T00 保持五欄，擴充套件沿用相同的選路規則。`model_dir` 給 `Tiny-Qwen4` 時讀 `R/Tiny-Qwen4`。保留既有的明確本機絕對目錄 | 指定絕對 `model_dir` 時不探索 R，不得再給 `--models-root`。測試不讀正式推論組態。模型目錄、外部清單與輸出不得混用 |
| 平放的既有 GGUF | 正式操作可明確指定 `--source` 指向本機絕對路徑的獨立清單，檔案相對於清單所在目錄，沿用上例的欄位與 S02 的可信摘要規則 | 不掃描 R。與顯式模型根、`--entry`、`--list` 互斥。只能指向清單同層的兩個檔名。原始檔不必改名或搬動 |

#### K01 開發版與可攜版的根判定

P 是專案或可攜目錄，R 是這次唯一的模型根。`cli/roots.rs` 先核實執行檔最終位置，以完整路徑元件依下表判定 P。判定期間不開任何模型，明示來源仍按上表優先。只在需要預設根時才把 P 轉成 `P/models`。

| 首個符合的情形 | 如何判定 | 反例 |
| --- | --- | --- |
| 開發版 | 完整後綴 `P/target/{cpu,gpu}/x86_64-pc-windows-msvc/{debug,release}/layerferry.exe`，P 取 `target` 的父目錄 | 即使 `release/` 旁也有標記和 `models/`，不得使用它們 |
| 可攜版 | `P/layerferry.exe` 同層有發布包的普通檔 `layerferry.portable`，內容精確為 ASCII `layerferry-portable-v1` 加一個 LF。按 S06 驗位置，無設定或路徑欄位 | 只複製 exe 不能自動取得可攜根。損壞或連結標記拒絕 |
| 自訂目錄或測試驅動器 | 不推測預設根。使用明確來源或明示 R。需要寫證據的測試另以 `--project-root` 指定既有專案絕對目錄，只用於排除輸出位置 | 不得用這個參數推導 R 或覆蓋前兩種 P。若前兩種再給此參數，報 `OPTION_CONFLICT` |

測試的 `--out` 必須在 P、執行檔目錄、選定 R 或獨立來源、參考環境及工作暫存之外，不得包住上述位置或任何輸入檔。清單放專案外，對照 CSV 可讀專案內指定檔。先核對既有父目錄，建立全新末段後、首次寫檔前再比身分。不走目前工作目錄、編譯機路徑或向上搜尋。選定 R 只讀，缺根報 `MODEL/ROOT_NOT_FOUND`，空根列零筆，禁止退回其他根、建立、搬家或下載。絕對 Tiny 位置與獨立兩片清單均不需探索 R。測試見 [K05 驗檔和搬移的分別放行](08-verification.md#k05-驗檔和搬移的分別放行)。

#### 固定布局與共用表

本節 P、R 僅表示路徑。`entry` 為相對 R 的選取鍵。Tiny 唯一鍵為 `Tiny-Qwen4`。正式鍵為 `家族/版本目錄`，例如 `Qwen4-35B-A3B/UD-Q4_K_M`。使用正斜線分隔，兩段各 1–96 個 ASCII 英數、底線、連字號或內嵌句點，首尾須為英數或底線。保留 `shared` 與 Windows 裝置名。列舉保留實際拼法，選取須完全相同。忽略 ASCII 大小寫後的碰撞視為衝突，禁止靠列舉先後取捨。中文、空格可用於本機絕對根，根與子路徑的檢查見 [S06 權重路徑與共用分片](06-model-placement.md#s06-權重路徑與共用分片)。

| 模型庫位置 | 內容與判斷 |
| --- | --- |
| `R/Tiny-Qwen4/` | 前述 `config.json`、`generation_config.json`、`model.safetensors`。不讀任意程式、權重旁的測試指令或替代摘要 |
| `R/Qwen4-35B-A3B/<release>/` | `<release>` 取本機 `UD-Q8_K_XL`、Q02 完整標籤或 K16 已登錄的修訂目錄。按已登錄的原始第一片檔名定位。第二片可放在同一目錄，檔名按該版的有序清單，本機 Q8 沿用上例含 Q6 的檔名 |
| `R/Qwen4-35B-A3B/shared/` | 可選的共享來源。建議名稱為第二片完整 SHA-256 的 64 個小寫十六進位字元加 `.gguf`。可透過版本清單指定原始檔名。名稱只定位，內容按 F07 重驗 |
| `R/Qwen4-35B-A3B/<slot>/source.json` | 可選的本機來源清單。適用自訂目錄、非標準檔名、同版多份副本或明確選用 shared。`<slot>` 可以是標準版本目錄。只准使用本節 schema 1，路徑基準為家族目錄 |

- **有清單。** 拒絕未知欄位、重複鍵、重複角色或錯序。取 `schema=1`、`profile`、`format=gguf-v3-le` 和 `shards`，每片依序核對 `role, split, path, bytes, sha256`。第一片路徑必須為 `<slot>/<檔名>`，第二片限 `<slot>/<檔名>` 或 `shared/<檔名>`。兩個位置都在同一模型家族。標準目錄名與 profile 也須一致。內建版本描述才提供可信的預期摘要，來源清單僅能完整重述及定位。明確清單損壞、缺檔或與內建紀錄不符時停止該項，不改用附近的檔案。
- **無清單。** 只對已登錄的標準家族與版本目錄展開內建清單。依上述固定原名及 shared 的完整摘要名，檢查兩個明確的第二片位置。只有一份時記錄所選路徑。兩處都存在時要求用 `source.json` 明選，兩處都缺時列出缺件，不搜尋其他家族或版本。沒有登錄的名稱只能列為待辨識。不得按修改時間、檔名相似度或剩餘記憶體選擇。
- **實例。** `UD-Q4_K_M/source.json` 可沿用 Q02 的 `qwen4-35b-a3b-ud-q4-k-m`，第一片填 `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`，第二片填 `shared/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`。兩片的長度、完整摘要按 M 那一列驗。只有同一份 IQ4_NL 表通過驗證才可供 XL 及 S 另行引用。

#### 列舉與選取

1. **探索。** `inspect --list` 查 Tiny 和根下兩層目錄。只列檔名、長度、檔案身分與可選的 `source.json`，不讀權重資料、不開 CUDA。不把 shared 當成版本或遞迴掃描，只按 K13 查詢候選檔案屬性。不遞迴進入連結或版本內子樹。第一版單次最多 4,096 個項目、65,536 個目錄項、單份清單 64 KiB、清單累計 16 MiB。不論是否登錄，所有走訪的檔案和目錄均計入目錄項。讀到上限時只檢查是否仍有下一項，未完成時不得把前段結果當成全庫。普通列舉逐項釋放控制代碼，僅產生觀測報表。精確去重另走 K15。若全域超限或遍歷中斷，報 `LIMIT_EXCEEDED` 或讀取錯誤，標為不完整。禁止用不完整集合判定唯一性。
2. **顯示。** 按 entry 的 UTF-8 bytes 升序列出 `entry, profile, expected_architecture, release, roles, missing, status, reason`。每個角色分開顯示預期與觀測長度及本地或共用來源。`candidate` 只表示符合位置及基本長度，其他狀態為 `incomplete, conflict, invalid, unregistered`。單項同時有多個異常時，依無效路徑或清單、命名或來源衝突、未登錄、缺件的順序決定主要狀態。長度不符列為 invalid。附上其餘已知原因，未讀取的欄位保留未知。單項損壞保留首因，未影響的項目仍可列出。完整列舉成功可含失敗列，個別狀態與退出碼依 K13 分開。`inspect --entry` 對正式項目另讀目標檔頭，列出實際架構、各張量型別和 F07 證據。未知模型不載入其程式碼。
3. **精確選取。** `--entry` 直接定位一個項目，核對家族、目錄及路徑碰撞，不以清單序號選取。僅指定 `profile` 時，完整列舉所有宣告或對應這個 profile 的項目，包含有缺件的副本。已登錄且確知零筆報 `MODEL_NOT_FOUND`，多筆報 `MODEL_AMBIGUOUS` 並列選取鍵。同家族的壞清單導致候選歸屬無法確定時也報歧義，要求明選。未登錄規格若要求執行則報 `UNSUPPORTED_MODEL`。只有一筆仍要驗該項。`--entry` 與明示 profile 並用須相符。版本內及共用候選都出現又未明選時同樣報 `MODEL_AMBIGUOUS`。正式 `plan/run/bench` 保持組態中的確切 profile。未指定模型不得默認第一筆。
4. **交接。** 先依 S06 重新開啟並比對目錄與檔案身分，按 K14 確定選取生效。將實際來源、預期角色及相對位置凍結為唯讀選取結果，再依下節執行檢查。`inspection_id` 在讀目錄後形成，`model_id` 只在驗完兩片或 Tiny 三檔後形成。路徑、entry、掃描代次不參與 X04 的內容身分。同內容搬家可得到相同 model_id，檔案租約、路徑能力、預算與載入許可仍須重建。

#### K13 共用表的有界列舉

`catalog/scan.rs` 先按 entry 建立宣告，再由 `storage/directory.rs` 對**指定的檔名**查詢存在性、長度及檔案身分。明確清單只查指定的第二片，無清單的標準目錄才同查版本內及 shared 兩處。無關 shared 檔不展開、不驗雜湊，任一查詢均不得讀張量。`shared` 本身只算父目錄中的一項。

- 同一掃描以家族目錄身分和合法相對名稱為鍵，每一不同的 shared 目標至多查一次，含不存在的名稱。每次定點查詢占一個目錄項預算，同次已列出的同名子項不再加一次。最多 1,024 個不同 shared 目標，並受前述 65,536 總額限制。分別以 1,023、1,024、1,025 個目標驗邊界，再讓 4,096 個副本指向同一檔驗只查一次。逐條保留引用，另建目標到所有已知 entry 的反向清單。快照不完整時只列已知範圍。
- 找不到且無第二位置可用時回報所有相依條目缺件。長度錯列 invalid，兩處未明選列 conflict。與上次可比觀測的身分不同時標記「已變動，待重驗」。即使長度與身分相同也只給 candidate。內容改變由 F07 確認，同一受保護實體上使用相同預期內容的相依項一起失效，其他表不連帶撤銷。
- `inspect --list` 完整列舉回 0，空庫、未知家族及單項已知缺件均可有此結果，另列逐項狀態和計數。缺根回 3，任一全域上限超出回 3，無法遍歷或讀取必要屬性而不能判定完整集合回 `IO/READ_FAILED`、7。以首次終止遍歷的原因為準。不完整快照不得選唯一 profile、推定零份或出具完整盤點。明選仍可獨立核對其必要範圍。

#### K14 選取生效與來源變動

**選取只保證本次受保護的來源及最後一次完成的必要觀測。** 不宣稱檔案系統提供整庫原子快照。`catalog/select.rs` 先私存候選，再取得根、必要路徑、清單與兩片的保護，最後重新確認下列集合。檢查完成後才一次發布不可變的 `SelectedSource`。`scan_id` 只用於標記觀測先後。

| 入口 | 取得保護前後必須相符的範圍 |
| --- | --- |
| 只給 profile | 兩次完整、有界的同規格候選集合及歸屬不明項，含缺件副本。出現第二份或不明歸屬報 `MODEL_AMBIGUOUS` |
| 明選 entry | 僅重查根及家族的相關名稱碰撞、指定 slot、`source.json` 存在性與原始摘要、角色、配對及保護身分。其他明確無關的副本不阻擋 |
| 無清單的既定配對 | 另核對「清單不存在」及兩處第二片各自的存在性。兩份變成同時存在要明選，新增清單不得暗換候選 |
| 獨立清單 | 重查同層清單及兩個指定檔名與實體，無模型庫搜尋 |

兩次觀測各有完整的 K13 上限，不做無限重掃。可用 [Windows 目錄通知](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-readdirectorychangesw) 及早得知變動，不能用「沒有通知」代替第二次觀測。若使用通知，發生緩衝溢位或遺漏且無法在本次確認時停止。已選來源失去保護、清單內容改變或被另一份取代報 `SOURCE_CHANGED`。集合不完整沿用 K13 首因，禁止本次直接轉選。新操作才重查。

安裝者在模型庫外組成完整版本，同一磁碟區整個目錄就位。明選表時先備妥 shared，`source.json` 在暫存目錄最後加入。不得先把半成品放進有內建配對的標準目錄。引擎不負責安裝。分別在初掃後、第一片保護後及綁定後插入副本、共用表或清單。前兩者依上表拒絕失效的選取。綁定後只監督已持有的來源，不因無關增刪重綁。

#### 模型模組檔案分工

| `src/model/` 內的檔案 | 首次需要 | 責任與交付 | 驗收 |
| --- | --- | --- | --- |
| `profiles.rs` | T00 | 固定 Tiny 有序來源與摘要。正式 P0 加入 Q8，7a–7e 逐批登錄 Q02 的角色表、修訂與預期摘要 | L1、L5 |
| `reader.rs`、`verify.rs` | T00 | 將檔案租約和目錄組成 ModelSpec，逐片驗內容並消耗原描述交出 VerifiedModel | L1、L5 |
| `tiny.rs`、`safetensors.rs` | T00 | 解讀 Tiny 兩個 JSON 和有序角色，讀取 Safetensors 表頭與區間。T02 增加 Y06 映射驗算 | L1、L3 |
| `inventory.rs`、`identity.rs` | T00 | 產生與核對固定欄位 CSV，組合輸入、架構及有序來源身分 | L4、L5 |
| `view.rs` | T00 | 具名來源視圖、軸序、步幅、父區間與別名。P0 補合併及專家切片 | L3、L4 |
| `quant/layout.rs` | T02 | 先描述 Y11 的 Q8_0，之後按 Q02 增加 GGML 型別碼、區塊與列長。只提供布局 | L3、B3 |
| `catalog/scan.rs`、`catalog/select.rs` | P0 | 有界列舉與排序，解析唯一 entry、清單模式和衝突。底層開檔交由 storage | M1、L2 |
| `catalog/manifest.rs` | P0 | 解析來源清單、展開標準配對、比對固定 profile，交出指定兩個角色。不得從 CSV 動態授權 | L2、L5 |
| `gguf/header.rs`、`gguf/directory.rs` | P0 | 解讀有界鍵值及 split，依原序驗證目錄、區間、對齊和資料起點 | L1、L3 |
| `gguf/roles.rs`、`gguf/views.rs` | P0 | 比對主層、草稿、第二片及各量化帶，拆出邏輯 GDN、HC 和專家視圖 | L4、W1 |
| `tokenizer.rs`、`template.rs` | P0 | 由已驗詞表分詞及還原，處理固定模板與特殊 ID。取樣和實際交付留在 runtime | L6 |

### Q02 分片與量化區塊

**L1–L5、M1、R1。** 新增八組同一架構的候選。來源為 [Unsloth 固定版本](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)。[量化目錄對照表](../qwen4-quantizations.csv)逐組存放第一片、配對的 PLE 分片、編碼及靜態容量。這份表供重查與測試，不授予載入許可。首輪讀取發行者已配對的原始兩片，保留本機 Q8 既有的明確清單。未配對的單片、單檔合併、任意換表、轉檔及重新量化均不列入本次輸入。

| 發行標籤 | 第一片 `general.file_type` | 詞嵌入／輸出頭 | 第一片路由專家出現的編碼 | 第二片 |
| --- | ---: | --- | --- | --- |
| UD-Q6_K_XL | 18 | Q8_0／Q8_0 | Q6_K | Q8_0 |
| UD-Q6_K | 18 | Q6_K／Q8_0 | Q5_K、Q6_K | Q8_0 |
| UD-Q4_K_XL | 15 | IQ4_NL／Q6_K | Q4_K、Q5_K、Q6_K | IQ4_NL |
| UD-Q4_K_M | 15 | Q5_K／Q8_0 | IQ4_XS、Q4_K、Q5_K、Q6_K | IQ4_NL |
| UD-Q4_K_S | 14 | IQ4_NL／Q6_K | IQ4_XS、Q4_K、Q5_K | IQ4_NL |
| UD-Q5_K_M | 17 | Q5_K／Q8_0 | Q5_K、Q6_K | Q5_1 |
| UD-Q5_K_XL | 17 | Q6_K／Q8_0 | Q5_K、Q6_K | Q5_1 |
| UD-Q5_K_S | 16 | Q8_0／Q8_0 | IQ4_XS、Q4_K、Q5_K、Q6_K | Q5_1 |

1. **清單。** 沿用上方 schema 1 與角色順序。發行目錄的第一片、第二片分別對應 `backbone_with_nextn`、`ple`，split 依序為 0、1。首度登錄該標籤的 `profile` 為 `qwen4-35b-a3b-` 加發行標籤的 ASCII 小寫，底線改為連字號，例如 `qwen4-35b-a3b-ud-q4-k-m`。相同標籤的後續修訂依 K16。該版本第一片為 `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`，第二片序號為 `00002`。實際路徑可在來源根目錄內明確指定，分片身分以角色、長度與預期整檔摘要核對，不能由檔名或使用者自報的位數替代。
2. **組合。** 第一片要求 `qwen4exp`、`general.quantization_version=2` 和第 3 節的主網路結構。核對分片順序、名稱全集、原始各軸、每個型別及區間，另驗詞表、模板、特殊 ID 與 PLE 常數。第二片可僅含 split 三鍵，必須有唯一正確的表。多組共用同一份第二片時，只有核對預期完整摘要和角色相符才可引用。第一片不同仍是獨立模型。見[發行方的表格說明](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/README.md)。
3. **辨識。** 每個張量直接讀目錄的型別代碼。例如兩個 file_type 15 的檔案，M 使用 IQ4_XS 而 XL 沒有。檔案分類數字 15 不能當作張量型別 15。未知編碼可保留代碼與名稱，停止推導該張量大小，不准猜成最接近的位寬。可辨識部分不得拼成可執行計畫。
4. **可重查的證據。** 2026-12-21 依[來源檔案清單](https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/3260a77d6f04ad2a5b227b1915b6a1d148140fad?blobs=true)的檔長、LFS SHA-256 與 HTTP 區間回應，核對八個第一片的完整鍵值、各 911 筆目錄，以及按 LFS 摘要去重的三份第二片目錄。CSV 的 `tensor_info_sha256` 僅取第一片從第一個張量名稱長度到末筆 offset 結束的原始 bytes，本版本八組均為 `[10948108,11006548)`。不含前置鍵值與末端對齊。整檔摘要欄來自發行者，沒有讀完八組權重。正式驗證仍須在本機依 F07 重算全部內容，並核對實際目錄起點。
5. **比對界線。** 這些候選都使用 911+1 的命名集合。主幹 881 筆按名稱與原有形狀核對，再套用該版本的型別。停用的 30 筆草稿仍核對目錄、區間與摘要。八個候選的 `blk.40.ffn_gate_inp_shexp.weight` 為 [2048]，本機 Q8 為 [2048,1]。只按版本接受指定形狀，禁止全域移除長度 1 的軸。新組合的 MTP 保持停用，不能沿用 X10 的 Q8 步幅。

## 2. 從檔案到 VerifiedModel

1. **開檔**。以唯讀方式開啟，記下檔案身分與大小。清單中的相對路徑解析後須落在指定來源目錄。持有不允許替換或寫入的租約。Rust 保留來源控制代碼，讀取交接依 X05。禁止 CUDA 工作者另依路徑開啟權重。
2. **讀目錄**。GGUF 路徑首版只執行 little-endian GGUF v3。讀 magic、版本、張量數、鍵數，再讀有型別的鍵值及張量目錄。拒絕截斷、重複鍵、未知值型別、非法維度及超界字串。對字串使用實際 byte 長度，無尾端 NUL 假設。未知但型別可解讀的非必要鍵保留於檢查報告。
3. **限制資源**。首輪建議每片最多 256 MiB 目錄、65,536 鍵、1,000,000 張量、每陣列 4,194,304 元素、巢狀深度 4。這是 LayerFerry 檢查器的保護值。每次分配前以剩餘檔案長度、累計預算及整數上限驗算，超過時報 `LIMIT_EXCEEDED`，不能直接判定檔案損壞。
4. **驗區段**。先完成各片自己的對齊與區間檢查，再建立全域名稱索引。兩片均須宣告 `split.count=2`、`split.tensors.count=912`，依序為 911 與 1 個張量。第二片可以只有三個 split 鍵。不得要求它再提供架構或詞表。
5. **驗模型**。依下節比對名稱、型別、形狀、層幾何、輸入規則和必要算子。目錄檢查成功產生 `ModelSpec`，僅含檔案參照和視圖。以有界緩衝串流計算每片完整 SHA-256，全部吻合才產生 `VerifiedModel`。目錄摘要可提前發現錯配，不能代替整檔驗證。
6. **驗執行能力**。逐項核對目標裝置、型別、算子、布局與 Rust／CUDA 建置。通過[規劃與預算複查](03-placement.md)後才配置權重。載入中若取消、轉換失敗或實際放置不符，等待已提交工作完成，逆序釋放資源。

### F07 模型身分與試算升級

一個結果分別帶 `content_status`、`capacity_status` 和 `execution_status`。內容由 model 驗證，容量由 planner 判斷，實際能力由 runtime 和指定裝置工作者提供證據。三者不可互相代填。

| 狀態 | 識別及用途 | 失效與下一步 |
| --- | --- | --- |
| `inspected` | `inspection_id` 綁定檢查器版本、架構描述、分片順序、目錄摘要、當次檔案身分、長度與唯讀租約代次。可輸出視圖、缺件與容量候選 | 只限本次租約。不能保存為正式計畫、熱度、數值證據或前綴鍵。無預期完整摘要時到此為止 |
| `verified` | 在相同檔案租約上串流重算全部有序分片摘要，逐一對照清單，再用角色、內容摘要、有效輸入契約及架構描述摘要建立 `model_id` | 任一片不符即作廢所有相依候選，記錄檔案角色和失敗階段。禁止只把原識別欄位換名 |
| `validated` | 使用正式身分重建候選，複查布局、卡序、各池預算與[必要能力](01-modules.md#f01-受控查表能力)及[歷史長度與能力範圍](07-runtime.md#n06-歷史長度與能力範圍)，產生綁定 `model_id, plan_id, build_id, snapshot_id` 的單次載入許可，另綁 [X05 正式開檔與探測交接](07-runtime.md#x05-正式開檔與探測交接) 的實際來源 | 檔案失去租約、建置或必需組合異動就重驗。更換資源快照只重算相依成本，內容未能保證不變時重驗檔案 |
| `ready` | 實際配置符合計畫，隔離測試和事件核對完成，探測序列已清除 | 形狀偏差先阻止提交，再撤銷相應證據和依賴它的組合，見[啟動探測](07-runtime.md) |

M1、L5 用兩個合成檔維持相同檔名、大小、目錄和預期摘要，只在第二個檔的資料區改一個 byte。兩份可算出相同成本，後者必須停在 `DIGEST_MISMATCH`。另測驗證後路徑改指其他檔案、單片換代、相同權重換模板。R1、R2 更換 DLL 或只提供單卡一列證據時，不得授權雙卡 512 列。

#### K11 正式雙片的離線驗證

正式 P0 提供 `inspect --verify`，接受 S02 的單一正式來源。`cli/commands.rs` 呼叫 `model/reader.rs` 及 `model/verify.rs`，在同一保護期依次檢查兩片目錄、角色與完整內容。全程不建 CUDA context、不跑分詞、不建立推論實例。不帶 `--verify` 的單項 `inspect` 停在檔頭與目錄，`--list` 更早停止，三者分開計讀取量。

**正式識別。** H 表示沿用 N09 編碼取 SHA-256。摘要一律取原始 32 bytes，版本及數量為無號 64 位。`model/identity.rs` 依下列順序重建原件，並列出每一步摘要。

1. `files=[["backbone_with_nextn",first_sha],["ple",ple_sha]]`，兩項都用本次串流重算值。`input=H([settings_sha,template_sha,renderer_build_sha,tokenizer_build_sha,parse_special])`。兩份來源摘要按[固定輸入識別](#固定輸入識別的重算方式)取得。離線基準使用原始模板、不覆寫、`parse_special=false`。渲染和分詞各取該元件的版本、規則原件摘要和實作來源摘要三項依序編碼取 H，不含本機位置。元件描述由建置固定，不以空值猜測。實際覆寫或解析開關改變時按有效契約重建。
2. `arch=H([1,"qwen4exp","qwen4-35b-text-v1",geometry_sha,quant_layout_digest])`。`geometry_sha` 沿用上述 39 個 `qwen4exp.` 鍵的排序和原始編碼。布局取 [Q03](03-placement.md#q03-混合精度容量帳) 全目錄。`model_id=H([files,input,arch])`。標準目錄、平放、shared 和副本路徑均不入式。其他圖或映射須獨立版本化，Tiny 繼續用 T00 向量。
3. 結果列明 `profile, roles, inspection_id, content_status, capacity_status, execution_status, bytes_verified, model_id`。完整內容及描述齊備才回 0，容量和執行填未測。缺必要描述只列已驗片與缺項，無正式身分，回 `EVIDENCE/INCOMPLETE`。未知規格回 `CAPABILITY/UNSUPPORTED_MODEL`，錯序、缺片、錯摘要依 F11，首錯即撤銷。退出前排空來源，這份報告不能拿來代替另一次開檔。

S08-06 分別給平放清單、版本內第二片和明選共用表，同一建置及輸入契約須產生同一內容身分。令檔頭相同而中段改一 byte，預期在內容驗證失敗。Q8-A 的 CPU 隔離測試可在自己的保護期內使用同一驗證介面，L6 分詞與 GPU 探測仍須各自取得證據。

### 張量區間算法

依 [GGUF 格式](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)、[b11941 型別代碼](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/include/ggml.h#L389-L420)和[基本區塊](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-common.h#L237-L256)、[K 區塊](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-common.h#L323-L368)、[IQ4 區塊](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-common.h#L447-L460)凍結以下布局。這是目標解析集合。每種角色是否可用，仍依 Q02 的實際目錄與 Q07 的執行證據判定。F32、F16、BF16、Q8_0 先完成 Q8 基準，其餘六種按[開工計畫](../start-plan.md#各量化版本的開工順序)逐批加入。

| 代碼 | 型別 | 每區塊元素 | 區塊 bytes | 區塊內位移，半開範圍 |
| ---: | --- | ---: | ---: | --- |
| 0 | F32 | 1 | 4 | 單值 [0,4) |
| 1 | F16 | 1 | 2 | 單值 [0,2) |
| 7 | Q5_1 | 32 | 24 | d [0,2)、m [2,4)、高位 [4,8)、低位 [8,24) |
| 8 | Q8_0 | 32 | 34 | d [0,2)、有號碼 [2,34) |
| 12 | Q4_K | 256 | 144 | d、dmin 各 2，比例與最小值 [4,16)、低位 [16,144) |
| 13 | Q5_K | 256 | 176 | 前 16 同 Q4_K，高位 [16,48)、低位 [48,176) |
| 14 | Q6_K | 256 | 210 | 低位 [0,128)、高位 [128,192)、有號比例 [192,208)、d [208,210) |
| 20 | IQ4_NL | 32 | 18 | d [0,2)、非線性索引 [2,18) |
| 23 | IQ4_XS | 256 | 136 | d [0,2)、比例高位 [2,4)、比例低位 [4,8)、非線性索引 [8,136) |
| 30 | BF16 | 1 | 2 | 單值 [0,2) |

```text
A = general.alignment，缺省 32，要求正數且為 8 的倍數
align(x,A) = x + ((A - x mod A) mod A)
data_start = align(tensor_directory_end, A)
row_bytes = (ne[0] / block_elements) × block_bytes
length = row_bytes × product(ne[1:])
start = data_start + tensor.offset
end = start + length
```

維度數限 1–4，維度皆正，空乘積為 1。`ne[0]` 必須是每區塊元素數的整數倍，offset 須對齊，所有加乘不得溢位，且 `end ≤ file_bytes`。依 start 排序後，前段 end 不得超過下一段 start。允許對齊空隙，不能拿相鄰 offset 的差值當權重長度。檔案層拒絕重疊，只有已驗證的父張量才能建立內部切片視圖。

本次各組正式 GGUF 再限制 A=32，對照 b11941 讀取器的[對齊值為 2 的冪](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/gguf.cpp#L622-L637)，且[依目錄原順序累加填充後大小](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/gguf.cpp#L784-L816)。從預期 offset 0 開始，每項須等於預期值，之後累加 `align(length,A)`。例如 A=24 雖是 8 的倍數，仍不符合本機規格。不得先排序再宣稱原順序正確。本機三個目錄皆按原順序通過 A=32 的檢查。

### 區塊內的解碼順序

以下各索引從零起算。所有 d、dmin、m 以小端 FP16 取值並展開為 FP32。位元由低至高，低四位先於高四位。逐組核對有限性、碼值、比例及還原結果。合法的負比例、零與次正規數按原值處理，不能套用 KV 的比例下限。Q8_0 的嚴格讀取另依 Z08。含最小值或偏移的格式須計完整公式，不能見到 d=0 就把整組清零。讀取來源不重新量化。以下規則只約束一個區塊，絕不跨列收集元素。

- **Q4_K、Q5_K。** 每塊八組各 32 個。令 s 為 12 bytes 比例區。組 g 小於 4 時，比例與最小值取 `s[g]` 和 `s[g+4]` 的低六位。g 為 4–7 時，兩者低四位依次來自 `s[g+4]` 的低、高半 byte，高兩位分別取 `s[g−4]` 與 `s[g]` 的高兩位。組內 j 的低碼取低位區 `32×floor(g/2)+j`，偶組取低半、奇組取高半。Q5_K 再從高位區第 j 個 byte 的第 g 位補上 16。值為 `(d × 比例) × 碼 − dmin × 最小值`。核對[比例拆分](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L880-L887)、[四位元](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L1530-L1552)和[五位元](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L1732-L1757)。
- **Q6_K。** [兩半各 128 值](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L1940-L1969)。位置 `128h + 32g + j`，h 取 0、1，g 取 0–3，j 取 0–31。低位區 `64h + 32×(g mod 2) + j` 取半 byte，g 小於 2 取低半，否則高半。高位區 `32h+j` 從位元 2g 起取兩位。合成六位無號碼後減 32，乘上 d 與第 `8h + 2g + floor(j/16)` 個有號 int8 比例。不要把高位區解成連續 256 個兩位碼。
- **IQ4_NL、IQ4_XS。** 使用固定的 [16 項非線性碼表](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-common.h#L1120-L1122)。每 16 個索引 bytes 的低半依序產生前 16 個值，高半產生後 16 個。NL 每塊一組乘 d。XS 每塊八組，組 g 的六位比例由低位區第 g 個半 byte 與小端 16 位高位欄中自 2g 起的兩位組成，先減 32 再乘 d 及查表值。對照 [IQ4 解碼](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L2726-L2765)。IQ4_NL 與 Q4_K 平均每值位數相同，形狀限制和解碼均不同。
- **Q5_1、Q8_0。** [Q5_1](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L526-L551) 低碼依前後 16 個值取半 byte，位置 i 的第五位取小端 32 位高位欄的第 i 位，還原 `d × 無號碼 + m`。[Q8_0](https://github.com/ggml-org/llama.cpp/blob/b11941/ggml/src/ggml-quants.c#L553-L568) 為 d 乘各 int8。128 寬的 PLE 列各有 4 塊，列算法見 [Q06](06-model-placement.md#q06-多格式磁碟查表)。

### 建立可分配的權重群組

原始張量通過檢查後，依架構建立與[Q8 逐張量分配表](../q8-placement.csv)同欄位的角色與來源區間，輸出給規劃器。本機 Q8 第二片的 `per_layer_token_embd.weight` 產生外部表描述，記錄絕對起點 192、每列 136 bytes、有效列上限、各頭詞彙區間和消費層。`blk.1.ple_*` 的六個張量仍是主網路權重。按列讀取只影響大表，不能略過第二片身分、整檔摘要與內容區間驗證。

受控磁碟模式按[受控查表能力](01-modules.md#f01-受控查表能力)逐項驗證。Rust 讀取器保留 PLE 來源描述，跳過整表配置與映射。計算圖固定從 `RowStore` 收取按頭排序的列，storage 另驗讀取方式。

### Qwen4 預檢和可重建資料

參考[Strata 的預檢](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/gguf_preflight.py#L1-L5)、[模型族布局](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/core/family_layout.hpp#L1-L13)及[衍生檔版本](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/strata_control/prepared_files.py#L1-L11)。同一份描述包含 `profile, architecture, geometry, tensor_roles, quant_types, required_ops`。兩種來源必須還原相同的 Qwen4 運算順序，保留各自的層數、維度、量化和頭序。先驗角色及幾何，再查 Rust 和 CUDA 算子。未列入的架構、容器或來源組合回 `CAPABILITY/UNSUPPORTED_MODEL`。未支援的張量編碼回 `CAPABILITY/UNSUPPORTED_QUANT_TYPE`，包含目前未列入的 Q4_0、Q4_1 等。固定清單內已辨認出的錯片或錯誤內容依 F11 歸 MODEL。這些情況均不得產生可執行的配置計畫。

| 輸入 | 允許範圍 | 拒絕案例 |
| --- | --- | --- |
| 已登錄的 Qwen4 雙片 GGUF | 依 Q02 的版本、下節幾何與第 06 章 W1 驗證 | 只選到一片、載入不相符的草稿 |
| 固定 Tiny 三檔 | 只由 Tiny 測試入口建立文字主幹 | 缺一個 n-gram 分塊、套用正式 Q8 的專家寬度或詞表 |
| 衍生 trunk、pack | 只留作歷史資料對照 | 當作正式輸入、拼入原始兩片或取代來源驗證 |
| 測試用小模型 | [獨立參考測例](08-verification.md)以測試入口建立內部描述，重用下游介面 | 正式載入器接受測試標記來略過分片或雜湊限制 |

首版直接讀原始兩片。未來若需生成打包檔，快取鍵須含有序來源摘要、轉換器建置、選項、目標布局、格式版本及所需架構。寫入專案管理的暫存目錄，預留新舊檔共存空間。單一寫入者完成長度、內容摘要與回讀驗證後才發布新清單。中斷或版本不符時忽略未發布結果，舊讀者釋放租約前保留舊版。測兩個程序同時建檔、半成品、同路徑換權重及磁碟滿。只回收有建立紀錄且已無使用者的衍生檔，原始分片和外部程式的檔案永不交給快取清理。

## 3. 目標模型規格

下列幾何取自本機 Q8，Q02 的八組同名架構也必須逐項核對。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)提供主網路結構，首版不將此組形狀硬套到其他 GGUF。

| 檢查群組 | 必須成立 |
| --- | --- |
| 主網路 | `general.architecture=qwen4exp`。總層 41 減 NextN 1 得 40，隱藏寬度 2,048，殘差 4 路、低秩 256。原生上限 1,048,576 |
| 層型別 | `qwen4exp.attention.recurrent_layers` 和 `qwen4exp.attention.compress_ratios` 長度各 41。前 40 層重複十次 GDN、GDN、GDN、QSA，對應循環旗標 true、true、true、false 和壓縮率 0、0、0、4。第 40 層為 false、4，保留給 MTP |
| GDN | 卷積寬度 4、狀態寬度 128、16 組 K、32 組 V、內寬 4,096。QKV 共 8,192 通道 |
| QSA | 16 個 Q 頭、2 個 KV 頭、每頭 256 維。索引器 4 個查詢頭、鍵寬 128、預算 2,048。RoPE 維度 64、分段 [11,11,10,0]、基底 10,000,000 |
| MoE | 每層 256 個路由專家，選 8 個，另有一個共享專家。兩種專家中間寬度均為 512 |
| PLE | 零起算第 1 層，n-gram 長度 3，每種長度 8 頭，每列寬度 128，卷積寬度 4 |

### 原始張量清單

下表的型別只列本機 Q8。形狀依 GGUF 軸順序，首軸連續。表內各層名稱加上 `blk.i.`，除明列完整尾碼的 `ssm_a`、`ssm_dt.bias` 外均加 `.weight`。大括號展開為獨立名稱。張量型別須逐一核對，不能從檔名或 `general.file_type` 推斷。

| 範圍 | 名稱 | 形狀 | 型別 |
| --- | --- | --- | --- |
| 全域 | `token_embd`、`output` | 2048 × 248320 | Q8_0 |
| 全域 | `output_hc_down`、`output_hc_up` | 8192 × 256、256 × 8192 | Q8_0 |
| 全域 | `output_hc_norm` | 8192 | F32 |
| 各主層 | `hc_{attn,ffn}_norm` | 8192 | F32 |
| 各主層 | `hc_{attn,ffn}_down_inject` | 8192 × 260 | Q8_0 |
| 各主層 | `hc_{attn,ffn}_up` | 256 × 8192 | BF16 |
| 各主層 | `ffn_gate_inp`、`ffn_gate_inp_shexp` | 2048 × 256、2048 | F32 |
| 各主層 | `ffn_{gate,up}_exps`、`ffn_down_exps` | 2048 × 512 × 256、512 × 2048 × 256 | Q8_0 |
| 各主層 | `ffn_{gate,up}_shexp`、`ffn_down_shexp` | 2048 × 512、512 × 2048 | BF16 |
| GDN | `attn_qkv_gate`、`ssm_out` | 2048 × 12288、4096 × 2048 | BF16 |
| GDN | `ssm_beta_alpha` | 2048 × 64 | Q8_0 |
| GDN | `ssm_a`、`ssm_dt.bias`、`ssm_norm`、`ssm_conv1d` | 32、32、128、4 × 8192 | F32 |
| QSA | `attn_q`、`attn_{k,v}`、`attn_output` | 2048 × 8192、2048 × 512、4096 × 2048 | BF16 |
| QSA | `attn_{q,k}_norm`、`indexer.{q,k}_norm` | 256、128 | F32 |
| QSA | `indexer.q_proj`、`indexer.k_proj` | 2048 × 512、2048 × 128 | BF16 |
| 第 1 層額外 | `ple_key`、`ple_value` | 2048 × 8192、2048 × 2048 | BF16 |
| 第 1 層額外 | `ple_norm_{conv,key,query}`、`ple_conv1d` | 8192、4 × 8192 | 前三個 F32，卷積 F16 |
| 第二片全域 | `per_layer_token_embd` | 128 × 160003584 | Q8_0 |

本機 Q8 第一片主網路張量共 `5 + 30×21 + 10×24 + 6 = 881` 個。另有 `blk.40` 的 30 個張量。它沿用 QSA 層名稱，但路由專家及兩個 down_inject 為 BF16，共享閘門輸入為 2048 × 1。另加 `nextn.` 下的 `hc_head_up`、`hc_head_down`、`eh_proj`（BF16，256 × 8192、8192 × 256、4096 × 2048）及 `enorm`、`hc_head_norm`、`hnorm`（F32，2048、8192、8192），均有 `.weight`。停用 MTP 時仍驗檔案，Rust 不為停用分支配置運算副本。發現額外配置仍計費並拒絕該計畫。

**八組候選的角色差異。** 上表 F32、F16、索引器投影與 PLE 的 key、value 維持原型別。各主層的 HC 上投影、三個共享專家投影、GDN 的 `ssm_out` 及 QSA 的 q、k、v、output 均為 Q8_0。`attn_qkv_gate` 只有 UD-Q5_K_M 為 Q6_K，其餘七組為 Q8_0。全域詞嵌入、輸出頭與第二片依 Q02。路由專家依[對照表](../qwen4-quantizations.csv)的 `expert_runs` 驗證。每段採「起始層=gate/up/down」，延續至下一起始層之前，末段到第 39 層。要求從 0 開始、嚴格遞增且完整覆蓋。其餘主幹角色保持上表型別。Rust 依 `profile` 取建置時凍結的版本描述，內含來源修訂、預期兩片身分、第一片目錄摘要及角色規則。schema 1 的來源清單仍只列檔案，執行時不把可修改的 CSV 當成設定。驗出額外、缺少或互換的角色即停止。這些約束也適用於只載入部分專家的計畫。

**八組的草稿區間。** `blk.40` 的 F32 共 11 筆，另有兩個 BF16 indexer 投影。其餘 17 筆在三組 UD-Q4 皆為 Q5_K，三組 UD-Q5 皆為 Q6_K，兩組 UD-Q6 皆為 Q8_0。依此驗區間與總量。首輪不載入草稿，仍須驗完整第一片。

**如何離線重建。** 從[本機逐張量表](../q8-placement.csv)取第一片 911 個名稱及形狀，保留原順序，只把原表內連續的 30 筆 `blk.40.` 依完整名稱 UTF-8 升序排列。依上文套用指定版本的形狀與編碼，從 offset 0 依序累加對齊後長度。每筆以小端依次串接名稱長度 u64、UTF-8 名稱、軸數 u32、各軸 u64、型別 u32 和相對位移 u64。2026-12-21 以此法重建的八份目錄各 58,440 bytes，SHA-256 逐份符合[對照表](../qwen4-quantizations.csv)。這是利用現有資料重現本批測例的方法。實際讀取器必須使用檔內次序，不得排序修補輸入。

## 4. 合併張量與邏輯視圖

`TensorView` 保存來源分片、父張量、實體區段、形狀、型別和各軸步幅。依 [Strata 轉換規則](https://github.com/Niko1221/Strata/blob/v0.2.28/terminal/tools/qwen4_split_gguf.py) 驗證下表。直接使用原始兩片時，可只建唯讀視圖，不必產生第二份權重檔案。

| 範圍 | 原張量 | 沿第二軸的列範圍與視圖名稱 |
| --- | --- | --- |
| 30 個 GDN 層 | `attn_qkv_gate` | [0,8192) → attn_qkv，[8192,12288) → attn_gate |
| 30 個 GDN 層 | `ssm_beta_alpha` | [0,32) → ssm_beta，[32,64) → ssm_alpha |
| 40 個主層 | `hc_attn_down_inject` | [0,256) → hc_attn_down，[256,260) → hc_attn_inject |
| 40 個主層 | `hc_ffn_down_inject` | [0,256) → hc_ffn_down，[256,260) → hc_ffn_inject |

每個視圖的檔案起點為父張量 start 加起始列乘 row_bytes。兩段須無縫覆蓋父張量。QSA 的 `attn_q` 按頭交錯排列查詢和閘門，不可套用 GDN 的連續切法。本機 Q8 主網路拆出 `881 + 30×2 + 40×2 = 1021` 個邏輯張量，資料長度仍為 38,800,790,016 bytes。

UD-Q5_K_M 的 `attn_qkv_gate` 每列為 `2048 ÷ 256 × 210 = 1,680` bytes。兩個子視圖依序為 13,762,560 和 6,881,280 bytes，合計 20,643,840。其餘七組的列距為 2,176 bytes。本機 Q8 的 BF16 父張量則為每列 4,096 bytes。三者列切點相同，檔案位移各自從父張量推導。

**實際算子的輸入。** [真實權重參考](08-verification.md#f08-真實權重的算子參考)採檔案首軸連續、輸出列乘輸入向量。HC 的 8,192 維 gamma 按四路各 2,048 分組。QSA 第 h 頭在 8,192 列的 `attn_q` 取 `[512h,512h+256)` 作查詢、`[512h+256,512h+512)` 作閘門。GDN 的前 8,192 列依序為 Q 2,048、K 2,048、V 4,096，餘下 4,096 列為 z。兩種卷積的首軸是時間，通道 c 的第 k 個係數在元素 `4c+k`。L5 同時核對第 0、1 及末頭的起訖，避免只查首尾形狀。

本機 Q8 主網路第 0–39 層的三個 `_exps` 張量各自按第三軸取專家 e，每段 `2048×512÷32×34 = 1,114,112` bytes。e 的區間為各自父張量起點加上 `[e×1114112,(e+1)×1114112)`。三段組成一位專家，檔案中不保證互相相鄰。若 CUDA 核心必須整塊配置或另行打包，規劃器只能採用可實現的配置粒度及實際額外成本。

### X10 草稿專家切片與所有權

每個父張量取實際矩陣軸 n0、n1 及專家軸 E，先驗 n0 是該型別區塊元素數的整數倍。`stride = (n0 / block_elements) × block_bytes × n1`，乘加均查溢位。核對 E×stride 等於緊密來源長度，再以父起點加 e×stride 取一段，拒絕越界、重疊、缺口與型別錯配。非緊密衍生布局需獨立描述及驗證，不能反推原檔位移。

下表為本機 Q8 的回歸向量。Q02 其他版本的三個步幅分開求值，草稿停用時仍按實際目錄驗完 30 個區間。

| 來源 | 每段 bytes | 每位三段 bytes | 每層 256 位 bytes |
| --- | ---: | ---: | ---: |
| 主層 0–39，Q8_0 | 1,114,112 | 3,342,336 | 855,638,016 |
| 草稿層 40，BF16 | 2,097,152 | 6,291,456 | 1,610,612,736 |

2026-12-20 依[逐張量表](../q8-placement.csv)核對本機原始第一片目錄，草稿 30 個張量共 1,718,373,376 bytes。錯用主層公式少算 754,974,720 bytes，且 `32×1114112 = 17×2097152`。對 e=32 至 224 每隔 32 位，在 gate、up、down 一般唯讀抽取起點 136 bytes。21 組錯誤起點均對到 17×(e/32) 的切片，與正確位置內容不同。這項抽查不證明 BF16 算子可執行。

本機 Q8 在 P4 後啟用草稿實驗時另建 `(40,e)` 的 256 鍵，三個投影同一計算者，不混入 F06 主層比例。該實驗先將草稿層與輸出頭同卡，查驗該卡 BF16、QSA、共享閘門及專家核心。詞嵌入跨卡取列須另計傳輸或明列副本。草稿 KV、索引、隱藏列與驗證私有分支各有 state_id 或版本，依 N12 驗峰值。無法表達此配置就拒絕該方案。

**L5、B3、D1、W2、C7**　對主層與草稿層分別覆蓋 0、1、17、32、255 號，驗首尾、相鄰無洞、完整覆蓋與內容。對本機 Q8 的 BF16 草稿投影刻意使用 Q8_0 步幅，即使未越界也要在載入前失敗。

## 5. Rust 詞表、分詞與模板

- 核對 `tokenizer.ggml.model=gpt2`、`tokenizer.ggml.pre=qwen4`、248,320 個 token、相同數量的類型、247,587 個合併規則。token ID 必須在詞表內。單獨記錄模板原始 bytes、詞表及特殊 token 設定的摘要。
- `tokenizer.ggml.eos_token_id=248046`、padding 為 248044，預設不自動加 BOS/EOS。PLE 的歷史分隔符號是 248044。生成停止集合依明確輸入契約建立，PLE 僅依其鍵切斷歷史。固定 token 重放不再套模板，聊天模式先渲染一次再分詞，沒有可驗證的模板時拒絕聊天模式。
- PLE 的 16 組 offset 與詞彙大小必須成對、非空、不越界。此版本從 0 開始，各區間首尾相接，最後一組結束於 160,003,086。表末另有 498 列填充。不可將填充當作詞彙，也不可要求最後一個有效 ID 等於最後一列。具體查表測例見[長上下文](05-context.md)。
- `src/model/` 從已驗證的第一片建立 ID、類型、原始 token bytes、合併順位及特殊符號索引。P0 先驗長度、ID 範圍、唯一映射、分詞規則和還原 bytes。Rust 分詞依下方固定 Qwen4 切分及 BPE 規則，按 UTF-8 位元組保存邊界。只接受已驗證的 `qwen4` 預分詞設定。固定 ID、普通原文及已知模板分開驗證，任何入口都不載入外部分詞 DLL。
- 以外部 [Qwen4 計算圖](https://github.com/ggml-org/llama.cpp/blob/b11941/src/models/qwen4exp.cpp) 對照本引擎的 PLE、四路殘差、GDN 的 sigmoid 輸出閘門、QSA 索引、路由與共享專家。在 SM 7.5，Tiny 按 Y06 展開 FP32。所有正式量化都保留原始編碼，算子依 N03 在指定邊界解碼，暫存與數值另驗。不得隱式降精度。
- 聊天僅處理已凍結模板的文字子集。Rust 以固定規則產生渲染 bytes，將模板原文摘要、規則版本與旗標一併綁定。未知模板或未支援的角色組合拒絕聊天入口，禁止自動套用別的模板。P2 自然提示必須由 Rust 重建下方固定 ID 與摘要。聊天另驗，不可用固定 ID 代替分詞或模板證據。

### 固定輸入識別的重算方式

本機第一片與衍生 trunk 的兩項輸入摘要一致。模板取 `tokenizer.chat_template` 的原始 UTF-8 內容，不含長度欄，不改換行。完整輸入設定取該鍵與所有 `tokenizer.ggml.` 前綴的鍵，本例共 11 項。按鍵的 UTF-8 bytes 升序排列，對每一項依次送入「8 bytes 小端鍵長度、鍵 bytes、4 bytes 小端 GGUF 值型別、原始編碼值」。字串與陣列保留 GGUF 的內部長度、元素型別及內容。這是 LayerFerry 的比對方法，不等於整檔摘要。

| 項目 | SHA-256 |
| --- | --- |
| 模板，11,373 bytes | `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78` |
| 完整輸入設定，11 項 | `41c3ea7e9f06c035b8f864be923170db29f46e3eef3892430491803af8c6fff3` |

**八組輸入的重查結果。** 2026-12-21 從 Q02 的固定來源以 HTTP 區間取得各第一片的 `[0,10948108)`。以本機 Q8 為基準，逐鍵比較原始鍵名、型別和值。70 項中只有 `general.file_type` 的值不同。八組的上述兩項輸入摘要一致。另對全部 39 項 `qwen4exp.` 鍵沿用相同的排序與串接方法，SHA-256 均為 `a34a372d4a8d20bb1f8c99a773cec7900f0b786b03a9a2b9ec659e2afbd47dd0`。因此可用同一份 L6 預期輸入驗這批候選。目錄型別、整檔內容、實際分詞器與 logits 仍須逐版驗證。

執行時另記實際模板覆寫、模板參數、分詞器建置與是否解析特殊符號。若 Rust 與獨立參考的渲染文字或 token ID 不一致，先改成明確的固定 ID 重放，原聊天路徑保留未通過紀錄。

#### 本機 b11941 詞表探測

2026-12-20 在 Windows x64 用 b11941（`19ff817fb`）核對上表清單。依[同版結構](https://github.com/ggml-org/llama.cpp/blob/b11941/include/llama.h#L320-L366)及[分片介面](https://github.com/ggml-org/llama.cpp/blob/b11941/include/llama.h#L522-L543)，只驗目錄和詞表。兩個失敗發生在不同階段。

| 入口與條件 | 觀察與處置 |
| --- | --- |
| [llama-tokenize](https://github.com/ggml-org/llama.cpp/blob/b11941/tools/tokenize/tokenize.cpp#L139-L151) 只給第一片 | 自動推導出檔名含 Q8 的第二片，找不到本機檔名含 Q6 的共用表。不改檔名，改驗明確清單 |
| `llama_model_load_from_splits` 依序傳兩個實際路徑，`vocab_only=true, no_alloc=true, n_gpu_layers=0`、空裝置清單 | 已讀 70 個鍵和 912 個張量。建立詞表時回報 `unknown pre-tokenizer type: 'qwen4'` 並回傳空指標。單獨給上述工具 trunk40 也在詞表階段失敗 |

本機 `llama.dll` SHA-256 為 `e6fd02e14c9f1d878120f6245f54250188a2b9cbf54543c26d4d10a01f580622`，`llama-tokenize.exe` 為 `d670e38e73214614888ad14a5f01fa012faecadd352fc8e533afba9a163c79e7`。[該版詞表分派](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama-vocab.cpp#L2753-L2762)會拒絕未知類型。[載入順序](https://github.com/ggml-org/llama.cpp/blob/b11941/src/llama.cpp#L350-L368)先載入詞表，不能靠預先給 ID 免除這個條件。沒有配置推論權重、跑圖或測速。

**外部歷史紀錄。** 這個失敗只屬於上述執行檔。LayerFerry 無須修復、重建或呼叫它。Rust 的 `vocab_load`、`text_tokenize` 與 `fixed_ids` 從 unknown 各自驗起。正式 P0 要求 Rust 驗出兩片、詞表、原文與區別測例，未通過則停止相依驗收。獨立權重抽查可另行進行。不得改寫 GGUF 的 pre 欄。

### 可重放的文字輸入

本機上述模板在未指定思考選項時選 high，`preserve_thinking` 預設為 true。[Strata 方言轉換](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/qwen4_dialect.py#L26-L66)會處理額外別名。LayerFerry 直接套用這份模板時只允許其原生值 `off / low / high / xhigh`。不把未知值自動改為 high。明確關閉與非 off 的等級衝突、明確開啟與 off 衝突，都在渲染前報 `INPUT`。Tiny 固定 ID 測試不進入聊天流程。

- 聊天測例顯式固定 `enable_thinking=false, reasoning_effort=off, preserve_thinking=true, add_generation_prompt=true`，另設保留原預設的對照。記錄渲染器與分詞器版本、參數的省略／明示、訊息角色、換行、特殊符號解析、渲染 bytes 摘要、ID 摘要、停止 ID 集合。停用思考僅是此測例條件。
- L6 加入含前輪思考的繁中對話、換行與程式碼、字面特殊符號、只給 ID、互斥參數。先比最終渲染和 ID，再比 PLE 與 logits。外部 API 若只回文字，無法證明輸入相同就分組。固定 ID 不再套用聊天參數。
- 首版以 token ID 停止。停止字串是選配，空字串、非法 UTF-8 或輸出器無對應能力時在接收前拒絕。輸出端按下節處理。

**L6 的自然輸入。** 為[雙卡驗收](01-modules.md#f05-雙卡基準與通過條件)固定一份可重建的繁中材料。取本專案 [7441541 的架構文件](https://github.com/HsinPu/LayerFerry/blob/7441541b0bfc97a096c4336e8e5e190a71e5085b/docs/architecture.md) 的 Git blob，14,700 bytes，SHA-256 為 `7f6922728e5e35b5836279485b1584dbabcb887d7c2542f1e474a7524de02eb6`。讀原始 UTF-8 與 LF，無 BOM，連接兩份原文，不加分隔，關閉特殊符號解析、模板與自動 BOS／EOS。以固定建置一次分詞，取前 4,096 個 ID 作為獨立測例 `p2-text-v1`，不足就標為測例不成立。這是事前建立 ID 測例的規則，正式請求不做隱性截斷。

基準產生者先保存分詞器版本、完整來源摘要與所選 ID 的小端摘要，再把同一份固定 ID 給兩條路徑。渲染與分詞一致性另用聊天案例驗證。`248044`、`248046`、合法的 0 各自測試，媒體輸入未啟用時不得用特殊佔位符推斷影像已載入。輸出端分開保存原始 ID、尚不能發布的 bytes 與已交付序號，恢復依[續跑所需的輸出狀態](05-context.md#f16-續跑所需的輸出狀態)。

#### 離線分詞對照值

2026-12-20 從第一片讀取原始詞表與合併順序，參照固定版 Strata 的[切分式](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/strata_tokenizer.py#L64-L72)、[Qwen4 切分選擇](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/strata_tokenizer.py#L171-L178)、[整段優先選項](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/strata_tokenizer.py#L102-L103)和[整段命中規則](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/tools/strata_tokenizer.py#L434-L458)。不做 Unicode 正規化，對完整兩份連文切分。每段做 GPT-2 位元組映射，`ignore_merges=true` 時先查整段是否為單一詞，未命中才依合併順位做 BPE。

用 Python 3.12.10、regex 2026.5.9 逐步合併，另用 tokenizers 0.23.2 的 Split、ByteLevel（不加前置空白、不再套內建切分式）與 BPE 計算。兩邊共用原始詞表與切分規則，全部 ID 一致且可還原原文。摘要按 [P2](01-modules.md#n02-自然輸入與滿長驗收) 及 F05 的無號 32 位小端格式逐個串接。

| `p2-text-v1` 資料 | 數量 | SHA-256 |
| --- | ---: | --- |
| 兩份連文 | 29,400 bytes | `39067ecbfd200851e13258ddb7a838917e17eef8f03e194bbc1588535f3fd6cf` |
| 完整 ID | 9,356 | `84e6eab7b2806e2c2f8b13eec35faad3b53497a06c9663246bb99dd15e4705db` |
| 固定提示 ID | 4,096 | `6c6cc7b0d998b41af5b39339b6a2506ced514789d193ee44c1423fd6d24dc3f8` |

這份繁中資料關掉整段優先仍得到相同 ID。L6 另用不含引號或空白的 `anjutnya`，開啟應為 `[155791]`，關閉會拆成 `[50341,330,22178]`。兩項都要對。這些值只建立可重放輸入，未證明聊天等價、原生詞表相容或自然生成滿長。

### X02 文字取樣與可見性

以下為 LayerFerry 的固定文字測例政策 `text-v1`。只適用本機已驗詞表和通過相同 L6 檢查的 Q02 版本。每版重新核對完整輸入設定與分詞向量。若不符，分開記錄差異，停止沿用此政策及相依的 P2 驗收。先驗詞表類型、特殊 ID 和控制符文字，按 ID 建立輸入許可、生成遮罩、停止集合及顯示動作四份資料。把政策版本、四份資料摘要、初始思考狀態和顯示選項寫入 F05，修改即另組。

| 詞表項目 | 輸入 | 生成與交付 |
| --- | --- | --- |
| 類型 1，248,044 項 | 自然文字及固定 ID 可用 | 可取樣，按原始 token bytes 處理 |
| 248044、248045 | 分隔或開頭只允許已驗模板或明列的診斷輸入 | 遮罩。248044 仍依第 05 章切斷 PLE 前文 |
| 248046 | 模板或明列的診斷 | 可取樣且唯一停止 ID，計數並依 N11 結尾 |
| 248068、248069 | 模板或明列的診斷 | 分別開啟、關閉思考，標記本身不可見 |
| 其餘類型 3 控制符、類型 5 的 243 項 | 純文字拒絕工具、媒體、其他控制符及保留項 | 全遮罩，另開功能須重驗 |

固定提示及續段預設只含類型 1，聊天只信任渲染器明列的特殊位置，使用者文字不解析為控制符。保留未遮罩前的 logits，僅在允許集合做有限性、非空及同分檢查。強制 ID 另驗輸入資格，不能以 argmax 偷換。分數 3、2、1 依序給 248077、248046、42，其餘更低，須選 EOS。

P2 起始在思考外，隱藏正文。聊天依模板明訂初態。開關重複時維持該狀態，原始 ID 仍計數並按需要送回模型。只有放行的 bytes 進 N11，隱藏期間不重置可見尾段。遇 EOS 或上限即結尾，不補關閉符。狀態與尾段隨取樣原子提交、失敗回復、續跑還原。`[248068,42,248069,42,248046]` 首字在第 4 筆，另組允許顯示正文時在第 2 筆。

**M6、L6、R6、V4**　相同 logits、相同規則得到相同 ID、停止位置、可見 bytes 與首字序號。改規則應另組。另測跨步開關思考、思考尚未結束即 EOS、隱藏區內的停止字串。

### N11 末筆輸出與尾段處理

**每一筆的順序。** 提交前先為最壞情況預留交付空間，在私有狀態處理 token，連同原始 ID、輸出序號與尾段一起提交。寫入者只消費已定案的 bytes，依[串流寫入與慢讀恢復](07-runtime.md#n15-串流寫入與慢讀恢復)派送。

1. 停止 ID 和被隱藏的內容不加入可見位元組流。選配停止字串只比對可見原始 bytes，可跨 token。先遇到完整結尾者停止，同一結尾優先較長者，再按設定順序。捨棄命中的字串及其後內容。未命中僅保留仍可能成為停止字串的最長後綴，至多 `最長停止字串 bytes − 1`。
2. 將確定可見的部分交給 [UTF-8 增量解碼器](https://encoding.spec.whatwg.org/#utf-8-decoder)。保留最多 3 個未滿 bytes，無效序列以 U+FFFD 取代並累計，記錄來源序號範圍。停止比對和 UTF-8 尾段分開保存。單筆空間須含原有兩個尾段、最大新 token 及替代字元展開，必要時按輸入總 bytes 的三倍保守預留。
3. 已知正常用完配額或遇停止 ID，先放行未命中的字串前綴。命中停止字串只放行命中前的資料。再結束解碼，把殘缺字元的替代 bytes 併入**同一筆末序號**，之後才能核發該筆寫入。停止 ID 本身不顯示，該筆仍可攜帶前文。沒有取樣就沒有終結序號。取消或當步故障不合成尾筆，未發布狀態依 F04 丟棄或保留供合法重試。

| L6、C5、R6 的輸入與結束原因 | 必須看到的結果 |
| --- | --- |
| 唯一 token 為 `E4`，上限 1 | 第 1 筆送 `EF BF BD`，替代一次，無第 2 筆 |
| `E4` 後接 `B8 AD` 或 EOS | 第一筆零 bytes。第二筆分別送「中」或一個替代字元，首字時間只在有可見內容時產生 |
| 停止字串 `AB`，先出 `A` | 到上限送 A，下一筆若是 B 則兩筆皆不顯示該字串。若先取消，不另行補送 A |

每例比對取樣數、可見 bytes、替代次數、寫入與確認序號。檢查點保留未滿的兩種尾段，續跑不可重新解碼已定案的文字。

## 6. 驗收

| 編號 | 測例 | 預期結果 |
| --- | --- | --- |
| L1 | Rust 直接讀正式兩片，無衍生檔或外部引擎 | 原始 912 個張量、主網路 1,021 個視圖，名稱、形狀、型別、編碼長度吻合該版目錄及容量帳。本機 Q8 另驗[逐層帳](../q8-layers.csv) |
| L2 | 序號反轉、第二片遺失、錯誤 PLE、同檔兩次 | `SHARD_MISMATCH` 或 `DIGEST_MISMATCH`，不能掃目錄猜替代品 |
| L3 | 截斷、重疊、未對齊、整數溢位、32、256 元素區塊各測首軸少一與多一，另測 A=24 | 非法區段報 `INVALID_RANGE` 並定位可疑區段。A=24 可通過一般對齊運算，仍須因偏離固定規格拒絕 |
| L4 | 未知量化、漏一個 gate、錯誤壓縮率、兩種表示同時出現 | 回報第一個不相容鍵與完整缺件表，區分來源不符、規格未支援與算子缺失 |
| L5 | 比較各視圖首尾列、專家 0 與 255，修改一個權重 byte | 前者與獨立解碼的原區間逐列核對，後者即使目錄不變也必須摘要失敗。故障注入只對合成檔進行，目錄試算不能輾轉授權舊計畫 |
| L6 | 繁中、程式碼、空白、換行、特殊符號、已切詞序列 | 比對模板結果、token ID、PLE 列號、第一步 logits 與跨 token 的 UTF-8 尾段。另驗整段優先、正常尾段和取消。模板不一致時停止做速度比較 |

2026-12-20 已核對兩片完整 SHA-256、三個目錄摘要、L1 的區間與上方離線輸入。b11941 的詞表失敗只供比較。正式 GGUF 尚無 Rust 載入、分詞、L5 逐列比較或推論結果。
