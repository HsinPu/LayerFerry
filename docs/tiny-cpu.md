# Tiny Qwen4 CPU 使用與驗證

[回到專案](../README.md) · [架構總覽](architecture.md) · [開工計畫](start-plan.md)

**v0.1.0** 在 Windows x64 直接執行 [Tiny Qwen4 MoE 的固定三檔](https://huggingface.co/tiny-random/qwen4-moe/tree/63b032856688b3841b0d968ef6ff6a2fab6c48dc)。這是隨機初始化的模型。用數字 ID 驗證載入、每層運算、歷史及下一個 token，輸出無法用來判斷回答品質。Rust 的推論過程不啟動 Python、外部模型服務或 CUDA。

## 建置與試跑

在專案根目錄開啟已載入 MSVC x64 和 Windows SDK 的 PowerShell。使用 rustup 與[專案固定工具鏈](../rust-toolchain.toml)。請確認 `link.exe` 來自 MSVC。工具或相依尚未快取時，首次準備需要網路。

```powershell
rustc -Vv
cargo fetch --locked --target x86_64-pc-windows-msvc
.\tools\fetch-tiny.ps1
cargo build --release --frozen --no-default-features --bin layerferry
$exe = (Resolve-Path .\target\cpu\x86_64-pc-windows-msvc\release\layerferry.exe).Path
& $exe --version
$result = & $exe tiny infer --ids "42" --max-new-tokens 8 | ConvertFrom-Json
$result.generated_ids -join ", "
```

預期版本為 `layerferry 0.1.0`，輸出為 `14510, 147909, 106987, 195814, 183478, 130744, 195814, 216620`。第一個 ID 的原始分數約為 `0.13725555`。每個原生指令結束碼應為 0。出錯時直接看標準錯誤的 JSON，先查 `category`、`code`、`reason`。

- [下載工具](../tools/fetch-tiny.ps1)只取得 `config.json`、`generation_config.json`、`model.safetensors`。先在暫存檔核對 SHA-256，既有檔案不符會保留原檔並中止。也可自行放入同版的[三檔](design/02-gguf.md#tiny-qwen4-來源與張量驗證)，省略下載。
- 預設目錄為專案根下的 `models/Tiny-Qwen4/`。開發版從 `target/cpu/x86_64-pc-windows-msvc/{debug,release}/layerferry.exe` 的完整後綴定位。移出專案時可在執行檔旁放 `layerferry.portable`，內容為 ASCII 的 `layerferry-portable-v1` 加一個 LF，並將 `models/` 放在旁邊。
- 指定其他位置時，`--models-root D:\models` 會再接 `Tiny-Qwen4`，`--model-dir D:\checkpoints\tiny` 則直指三檔所在目錄。兩者互斥，須給本機磁碟絕對路徑，禁止 `..`、捷徑式重解析點及 UNC。僅接受固定版權重。路徑不存在時不回退，不自動下載。
- 原始碼、版本和公開對照資料隨 Git 追蹤。權重、建置輸出、私有工具與測試報告留在本機。

## 觀察推論

```powershell
$r = & $exe tiny infer --ids "7,0,42" --chunk-size 2 --max-new-tokens 0 --trace | ConvertFrom-Json
$r.predictions
$r.trace.ple_rows -join ", "
$r.trace.layers[0].experts -join ", "
```

本例分兩次處理三個輸入，末列預測 ID `14510`。第 0 層依序選出 `20, 21, 15, 8, 18, 11, 9, 12`。第 1 層查表列號可核對[實檔測試](../tests/tiny.rs)。

| 參數或輸出 | 行為 |
| --- | --- |
| `--ids` | 1 至 4,096 個以逗號分隔的十進位整數，每個介於 0–248319。PowerShell 請用引號包住整串。無分詞、模板、自動 BOS 或圖像處理 |
| `--chunk-size` | 1–512，預設 8。控制提示分塊。生成後一次只送回一個 ID |
| `--max-new-tokens` | 0–128，預設 8。設為 0 時取得觀察結果，`generated_ids` 為空。生成時每步取最高分，同分取小 ID |
| `--trace` | 末個已處理位置的 PLE 列、八層注意力輸入輸出、專家 ID 和權重、MLP、殘差、QSA 所選位置及輸出頭前向量 |
| `--logits` | 輸出最後一個已處理位置的全部 248,320 個分數。預設只輸出數量及每次預測的 ID、位置與原始分數 |
| `stop_reason` | 只觀察為 `observe`，達上限為 `length`，生成 248044 或 248046 為 `eos`。停止 ID 計入輸出。提示中的這兩個 ID 不使生成提早停止，僅 248044 會切斷 PLE 的前文 |
| `processed`、`forwards` | 最後一個生成 ID 尚未送回。若實際生成 n 個，處理位置數為提示長度加 `max(0,n−1)`，forward 次數為提示塊數加 `max(0,n−1)` |

同一個 Rust 實例可重複呼叫。`generate` 每次建立空序列，函式庫直接回傳完整末列 logits。

```rust
use layerferry::{Request, TinyEngine};
use std::path::Path;

fn main() -> layerferry::Result<()> {
    let engine = TinyEngine::load(Path::new(r"D:\models\Tiny-Qwen4"))?;
    let result = engine.generate(Request::new(&[42], 8))?;
    println!("{:?}", result.generated_ids);
    Ok(())
}
```

## 已實作的資料流

| 階段 | 入口與責任 |
| --- | --- |
| 命令與輸入 | [cli](../src/cli/mod.rs) 分開推論與驗檔。[contract](../src/contract/source.rs) 拒絕重複 JSON 鍵、過深巢狀和不完整輸入 |
| 來源保護 | [storage](../src/storage/lease.rs) 持有唯讀檔案和祖先目錄，記錄檔案識別與長度。每次讀取上限 1 MiB，短讀即失敗 |
| 解析與驗證 | [model](../src/model/reader.rs) 驗固定設定及 Safetensors，依物理順序重建[張量帳](tiny-qwen4-tensors.csv)，檢查完整覆蓋、雜湊及模型身分。395 個 BF16 加 3 個 I64，文字 334、視覺 33、草稿 31。只有文字來源交給運算 |
| 權重預算 | [planner](../src/planner/budget.rs) 核算文字來源 9,860,312 bytes。[view](../src/model/view.rs) 每個文字來源只取一次，逐筆扣除預算，載完必須歸零。常駐資料為 FP32 19,683,200、PLE BF16 18,432、I64 280，合計 19,701,912 bytes。另有 KV、運算暫存、私有副本與配置器成本 |
| 八層圖 | [qwen4](../src/qwen4/forward.rs) 依序處理嵌入、四路殘差、六個 GDN 層和兩個 QSA 層。第 1 層使用 [PLE](../src/qwen4/ple.rs) 的 128 個數字順序分塊，在 RAM 查 16 列。[CPU 專家](../src/cpu/moe.rs) 每層 32 選 8，依權重加總並加入共享分支 |
| 狀態與取樣 | [context](../src/context/sequence.rs) 保存 GDN、KV、索引及 PLE 歷史。每塊先更新私有狀態，全部成功再提交。[runtime](../src/runtime/executor.rs) 取末列分數、記錄預測與送回下一個 ID |
| 驗檔證據 | [telemetry](../src/telemetry/writer.rs) 封存單次及整批摘要。推論預設只向標準輸出寫 JSON，不在模型目錄寫入結果 |

## 本機驗檔

```powershell
cargo fmt --all --check
cargo clippy --frozen --all-targets --no-default-features -- -D warnings
cargo test --release --frozen --no-default-features
cargo test --release --frozen --no-default-features --test tiny -- --ignored
```

第一個測試命令不需要權重。最後一個會開啟 `models/Tiny-Qwen4/`，涵蓋全詞表、查表、分塊一致性、4,096＋128 與可攜副本。故意損毀的測例只修改外部暫存副本，一個改動資料 byte，另一個交換嵌入表兩軸。

另用下列 PowerShell 建立專案外的 [schema 1 清單](start-plan.md#第一份測試清單)，透過[外部監看腳本](../tests/verify.ps1)獨立執行兩次 `test tiny verify`。先建置 release 版並確認系統暫存目錄在專案和模型庫以外。

```powershell
$suite = Join-Path $env:TEMP ("lf-" + [guid]::NewGuid().ToString("N") + ".json")
$data = [ordered]@{
    schema = 1
    scope = "verify"
    profile = "tiny-qwen4-v1"
    model_dir = "Tiny-Qwen4"
    inventory = (Resolve-Path .\docs\tiny-qwen4-tensors.csv).Path
}
[IO.File]::WriteAllText($suite, ($data | ConvertTo-Json))
.\tests\verify.ps1 -Suite $suite
```

第一行 `Evidence` 會列出本次專用目錄，內含 `t00-001`、`t00-002` 及 `watch`。監看腳本核對執行檔、清單、檔案長度與雜湊、不同 run 和 batch，以及結案時的讀取、取消和租約計數。只有驗檔成功尚不能證明計算正確，運算另依下節比對。

## 獨立數值對照

這一節只在開發時需要。使用兩個獨立於 Rust 的上游 CPU 路徑。A 每次從完整前綴重算，B 累積分塊快取。短生成每一步都核對 A 與 B。長生成由 B 逐步選 128 次，最後再把 4,096 個輸入和前 127 個輸出交給 A，一次重算第 4,223 個位置。

1. 在專案和模型庫外準備 CPython 3.12.10 x64 的獨立環境。版本取自 [requirements.txt](../tests/reference/requirements.txt)。另備 `torch==2.14.0+cu126` 和 [Transformers 原始封存檔](https://codeload.github.com/huggingface/transformers/zip/810061e9e7a4f93ba6278e33b05e996a84d1a4e8)，後者在本機取得的 SHA-256 是 `dcfed60eee428905430f65ee5660763c6773f8488ae054d39aade9d2fbf5578a`。原生模型檔摘要會在載入前再次檢查。torch 只用 CPU。
2. 以下以已備妥合適 torch wheel、Transformers 封存檔及所需套件快取為例。`D:\lf-ref`、`D:\lf-wheels` 請替換為實際的外部目錄。若環境已備妥可直接從下一段開始。此處是版本清單，完整的 [Y12 wheel 雜湊鎖](design/07-runtime.md#y12-參考環境與離線重建)仍待交付。

```powershell
$work = "D:\lf-ref"
$wheels = "D:\lf-wheels"
$archive = Join-Path $wheels "transformers.zip"
if ((Get-FileHash $archive).Hash -ne "dcfed60eee428905430f65ee5660763c6773f8488ae054d39aade9d2fbf5578a") { throw "Wrong archive" }
py -3.12 -m venv --without-pip "$work\venv"
$py = Join-Path $work "venv\Scripts\python.exe"
uv pip install --offline --python $py --find-links $wheels --no-deps -r .\tests\reference\requirements.txt "torch==2.14.0+cu126" $archive
uv pip check --python $py --offline
```

[產生器](../tests/reference/generate.py)直接讀固定的本機三檔，啟用 `eval`、`inference_mode`、單執行緒 FP32 eager，禁用遠端下載與 GPU。整併 128 份 PLE，排除 31 份 MTP 後逐值對照上游實際的 240 個鍵，確認沒有缺失或多餘項目。上游類別載入視覺權重但不使用圖像輸入。Rust 只載入文字圖。

[比對器](../tests/reference/compare.py)核對來源與陣列摘要後才執行 Rust。兩組測試各用新的目錄。`$py` 指向上面的隔離環境，`$exe` 沿用建置步驟。保留兩個報告，原生組有差異時會以非零結束碼退出。

```powershell
$model = (Resolve-Path .\models\Tiny-Qwen4).Path
$run = Join-Path $work ([guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $run | Out-Null
$env:HF_HOME = Join-Path $run "hf-cache"
& $py -I tests/reference/generate.py --model $model --out "$run\native" --extended --long-decode
if ($LASTEXITCODE) { throw "Native reference failed" }
& $py -I tests/reference/generate.py --model $model --out "$run\stable" --extended --long-decode --stable-index
if ($LASTEXITCODE) { throw "Stable reference failed" }
& $py -I tests/reference/compare.py --model $model --exe $exe --reference "$run\native" --report "$run\native.json"
$nativeExit = $LASTEXITCODE
& $py -I tests/reference/compare.py --model $model --exe $exe --reference "$run\stable" --report "$run\stable.json"
if ($LASTEXITCODE) { throw "Stable comparison failed" }
"Native exit $nativeExit. Inspect both reports in $run"
```

不加延伸選項時有 31 個短檢查點。`--extended` 加入 18 個長度邊界，`--long-decode` 再加入一次 4,096＋128。每個檢查點每條路徑各有 61 個陣列，含末列完整 logits、隱藏向量、PLE 列、八層各七項及兩個 QSA 選列集合。QSA 排除 padding 後按位置比較。整數須相等，浮點須有限，逐元素允差為 `1e-5 + 1e-5 × abs(參考值)`。每步生成另驗 ID、分數與位置，並檢查 forward 次數、模型和布局身分。

## 驗證結果

2026-12-21，Windows 10 x64 19045、Intel Xeon E5-2697 v4、Rust 1.99.1、MSVC 14.44.35229、Windows SDK 10.0.26100.0、CPU release。Python 參考採上述版本，Transformers 5.28.0.dev0 固定提交 `810061e9`。兩次建置參考使用不同的虛擬環境，torch 來自同一份已核對安裝，第二次從本機快取離線重建其他相依。這些數據只評估正確性。

| 驗證 | 實測 |
| --- | --- |
| Rust | 21 項單元、4 項離線整合、4 項 Tiny 實檔全部通過，另有 1 項 API 範例編譯通過。格式、Clippy 和 rustdoc 檢查通過 |
| T00 本機驗檔 | 同一執行檔獨立執行兩次。均取得同一模型 ID 和 398 筆來源，四個清理計數均為零。改動單一資料 byte 報 `DIGEST_MISMATCH`，交換嵌入軸報 `SHARD_MISMATCH` |
| 參考重建 | 兩份穩定選擇的 `reference.json` 與 50 份 NPZ 逐檔 SHA-256 相同，6,100 個陣列逐值相同 |
| 穩定的 QSA 同分選擇 | Rust 對 A、B 通過 50／50 個檢查點。logits 最大絕對差 `8.196e-8`，中間浮點值 `6.557e-7`，逐步入選分數 `4.471e-8` |
| 上游原生選擇 | 通過 48／50。前綴長 2,052、2,053 時，QSA 在零分同分組取了不同區塊，logits 最大絕對差 `7.314e-5`。這兩筆保留為差異 |
| 長序列貪婪生成 | 輸入 `id[t]=(17×t+42) mod 8192`，共 4,096 個，分塊 512。Rust 生成 128 個 ID，兩組上游 ID 均逐步相同。共 135 次 forward、4,223 個已處理位置、末個輸出 77697。128 個 ID 的 uint32 小端串接 SHA-256 為 `154a0f873d6226560f4dc2dd89882a3323db59b035bb0ceaec2d3f6fc78d06aa` |

兩組選擇依 [Y02](design/04-experts.md#y02-同分與排名邊界) 分開。原生組直接使用上游預設選擇器。穩定組在選取前讓[同一個上游選擇器](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1099-L1155)使用 `deterministic=True`，分數相同時較小的邏輯區塊優先。兩組分別從頭運算，容差一致，保留原始選列。

本次 release 執行檔 SHA-256 為 `4b987194eef7bd91e2b1bc9451a0c54d79095477936855510fdd10a43ab9e479`。這是本機建置的識別。重新編譯後應以當次摘要為準。模型 ID 和布局摘要另見[模型身分](design/02-gguf.md#t00-識別碼對照)及[混合量化的來源與布局](design/04-experts.md#k08-混合量化的來源與布局)。

**驗收界線。** 這次跑通固定 ID 的單序列 CPU。4,096＋128 為合成提示加自由生成，與設計中的強制續段和正式自然提示分開。尚待完成逐算子和全列診斷、強制重放與停止注入、完整故障矩陣、混合量化及正式 T09 報告。CUDA、正式雙片、文字分詞、磁碟查表和跨裝置分配尚未啟用。
