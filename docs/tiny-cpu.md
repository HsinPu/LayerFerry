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

目前預期版本為 `layerferry 0.1.34`，輸出為 `14510, 147909, 106987, 195814, 183478, 130744, 195814, 216620`。第一個 ID 的原始分數約為 `0.13725555`。每個原生指令結束碼應為 0。出錯時直接看標準錯誤的 JSON，先查 `category`、`code`、`reason`。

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
2. 以下以已備妥合適 torch wheel、Transformers 封存檔及所需套件快取為例。`D:\lf-ref`、`D:\lf-wheels` 請替換為實際的外部目錄。若環境已備妥可直接從下一段開始。這是舊版手動流程，不能代替 [Y12 雜湊鎖與離線重建](#v0124-y12-離線重建)。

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

## v0.1.34 CPU 實驗基準

區分三個結論：`stable-index-v1` 作為可重現的數值基準；`native` 是不可刪除的相容性對照；T03 與正式發布仍須通過完整矩陣。新增的 `cpu-experiment-v1` 只決定是否可開發及執行隔離的 GPU 基礎運算實驗，不核發全圖、模型推論、正式 T03 或發布資格。T00–T02 仍不建立 CUDA context。這個判定不授權異動系統、驅動或套件環境。

[判定工具](../tests/cpu_admission.py) 在原工作站以固定 v0.1.33 摘要連回兩份比較報告、逐站身分、Q8、Y03 和同分診斷。這些是歷史基準，並非本版重跑 Q8 或 Y03。重新核對固定模型及計算路徑、雙跑驗檔、正式 CPU CLI 兩組 50 個檢查點、時間界線、取消與部分發布。兩份完整報告只排除已獨立核實的 exe 摘要，其餘內容必須與各自基準精確相符；參考與 Rust 的浮點容差不變。新增差異、同數量換位置、舊差異消失或證據不全皆須人工複核。相容性保留 FAIL，不能靠已知失敗作為 PASS 取得正式資格。

從專案根啟用本機環境，備妥下節證據和 `v0133-ops-01`、`v0133-close-01`、`v0133-diagnosis-02.json`。須使用 v0.1.34 checkout，不能拿不同版本或跨建置的身份直接沿用。新目錄輸出 `admission.json`；核對實際欄位和摘要，不只看退出碼。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$job = Join-Path $base ('gate-' + [guid]::NewGuid().ToString('N').Substring(0,10))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tools/portable.py --out "$job/package"
if ($LASTEXITCODE) { throw 'CPU build' }
& $py -I tests/test_admission.py
if ($LASTEXITCODE) { throw 'policy tests' }
& $py -I tests/cpu_admission.py "$job/check"
if ($LASTEXITCODE) { throw 'experiment blocked' }
```

2026-12-23 Windows 10 x64 雙 Xeon E5-2697 v4，固定 Tiny、Rust 1.99.1 release CLI `f1cbd61b9f4529e41633363bbf387114a2520e5ddabc2e6be540ff002f6ce0e3`。穩定 50/50、原生 48/50，兩組各重跑兩次一致。首輪直接呼叫 lib-test 誤加 `--`，兩個 ignored 測試計數為零，故實驗未通過；修正後在新目錄全批重跑，驗證逾時、取消、部分發布和時限共五項，實驗資格通過。獨立實際取消首輪未捕捉到租約，單獨重試成功。Rust 119、Python 169。不沿用已知失敗為正式成功。

## v0.1.33 CPU 收尾

合併 v0.1.31–33 工作。以 Windows 開發用 [Rust 協調器](../examples/cpu_close.rs) 控制 `prepare → compare → audit → soak → final-audit`。雙模式及短例子任務仍交給固定的 `tests/phase1.py`；不是將 Python 連入發行版，也不是已實作任意 schema 2 測試。一般推論沿用同一個 Tiny FP32 引擎。這不是上游原生模式豁免，也不會建立 GPU context。

### 重現收尾驗收

沿用下節指定的工作站及外部套件。使用開發 checkout，先讓 `.local/activate.ps1` 設定平台。在開始到終態之間不得更換 EXE、測試腳本、模型或參考。準備與候選使用不同程序；兩次稽核都重新讀取 v2 封存及已綁定的父批次。`close-` 開頭的新工作名只接受英數與短橫線，建立在 `%LOCALAPPDATA%/LayerFerry` 下。失敗不可覆寫、不得把未確認的原始目錄副本當參考。請保留終端機的摘要。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$env:HF_HUB_OFFLINE = '1'
$label = 'close-' + [guid]::NewGuid().ToString('N').Substring(0,10)
$job = "$base/$label"
$aux = "$base/$label-extra"
New-Item -ItemType Directory -Path $aux -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --example cpu_close
if ($LASTEXITCODE) { throw 'coordinator tests' }
cargo build --release --frozen --no-default-features --examples
if ($LASTEXITCODE) { throw 'examples' }
& $py -I tools/portable.py --out "$aux/package"
if ($LASTEXITCODE) { throw 'portable build' }
& ./target/cpu/x86_64-pc-windows-msvc/release/examples/cpu_close.exe $label
$rc = $LASTEXITCODE
if ($rc -notin 0,1) { throw 'no confirmed result' }
if ($rc -eq 1) { Write-Warning 'CPU comparison or stress failed; retain evidence' }
```

`close.json` 包含雙模式首差、兩份批次摘要、測速和資源採樣。退出 1 表示有結果但未過，4 代表無法完成或核對；若沒有 `close.json`，不得以舊報告補足。協調器依賴子階段時限，尚未實作作業系統級網路封鎖及完整程序樹監督。開發驗收包不可代替正式 T09 放行。

若 `prepare` 已完成，改用下列指令重新執行候選與壓力測試。只能引用 `CHECKPOINT` 行所記成功參考批；新名稱不可重複，既有的候選失敗不得拿來續跑。參考批須仍在原位。同時修改協調器時，只有參考生產者、執行檔與環境摘要全部維持原樣才能引用；任何不一致都須重新準備。

```powershell
$prior = $label
$label = 'close-' + [guid]::NewGuid().ToString('N').Substring(0,10)
$job = "$base/$label"
$referencePin = Read-Host 'CHECKPOINT SHA-256'
& ./target/cpu/x86_64-pc-windows-msvc/release/examples/cpu_close.exe $label --resume $prior $referencePin
```

### 參考差異定位

[診斷器](../tests/reference/cpu_close_report.py) 對齊相同輸入的原生、穩定組及同分對照，按運算順序而非報告排序定位。針對相同 cutoff 檢查實際換入換出的完整四列及首差座標，再單列上游 Y03 的長票自驗。`--pin` 為外部保存的 `close.json` 摘要；報告輸出使用新的外部檔名。先依下文相關指令在 `$aux` 生成 `control`、`cache`、`qual-native`、`qual-stable`、`y03-stable`；`verified/lib-test.exe` 為執行 Y03 stable 的本版無預設功能測試檔，非 CLI。這些驗證各用原始參考，不能拿候選改寫。

`$ops` 是獨立算子證據目錄，`verified/<名稱>/report.json` 需來自相同測試執行檔，包含 qsa、gdn、hc、norm、moe、ple、head、y03-short、y03-short-native、z06-stable 與 y11。各站按下文逐站重跑方法建立。這是針對本次已知首差的診斷；若出現不同的失敗集合或上游摘要變動，需重新定位，不能沿用本次原因。不要混用不同版本的舊結果。

```powershell
& $py -I tests/reference/test_cpu_close_report.py
if ($LASTEXITCODE) { throw 'report tests' }
$pin = Read-Host 'close.json SHA-256'
& $py -I tests/reference/cpu_close_report.py $job $aux $ops "$base/$label-report.json" --pin $pin
if ($LASTEXITCODE) { throw 'not admitted; inspect report or error' }
```

### 連續請求與資源監測

每輪載入四次，每次權重共用 64 個分開的生成請求。固定四種前綴（含 0、分隔與詞彙上界），輪換 1、3、8、512 切票。每次插入一次非法 ID，再驗後續內容。相同前綴的 8 個 ID 和分數位元必須一致，這是跨請求自洽，不是獨立模型數值證明。每輪釋放引擎後由 Windows 讀取本程序 PrivateMemorySize64 及 HandleCount；以首輪為基準，後續不得增加超過 33,554,432 bytes 或 4 個 handle。這是有限觀察，不是無記憶體洩漏證明。

### v0.1.33 實測結論

2026-12-23 Windows 10 19045 x64，雙 Xeon E5-2697 v4，Rust 1.99.1 release、Tiny 固定三檔、FP32。CLI `e82eb069e4bdbc1abe0c34ad91a0baae88667b2d5b5c0cfbd6a3d1f5f50bbd68`，協調器 `12d14a1714014ad1af3708cf507f0b6a97d9c1ab33efd875e677296386556b36`。`close-v0133-01` 的 v2 參考批經重查，複製後的 337 檔相同仍不能沿用。首輪摘要的首差數值轉寫曾相差 1 ULP，已在開發建置啟用 `serde_json/float_roundtrip` 並加位元回歸；`close-v0133-02` 只沿用通過的參考批，重跑候選、測速、壓力與雙重稽核。兩版原始 FP32 比較檔逐位元相同，最終摘要與候選首差逐值相符。正式 CPU 包重建 SHA 一致。

- 118 個 Rust 測試、166 個 Python 測試通過，未加計重跑或同一檢查點的重複對照。短例 31/31。長例穩定 FP32 50/50、Y11 261/261、Y03 278 筆狀態通過。七組逐站報告（GDN、QSA、HC、Norm、MoE、PLE、Head）均 PASS。
- 原生 FP32 48/50，既有 78 處差異未增加。2052 與 2053 的 A/B 首個不同欄都在第 3 層選列，分界皆為 0 同分，前者 1400–1403 換為 980–983，後者 1876–1879 換為 724–727。Y11 原生 256/261，另有 4132、4191、4220；未修改上游 Y03 在 M=2052 第 7 層自驗失敗，因此沒有核發原生長例資格。診斷回 1，不豁免已知差異。
- 最終連續測試 58.242 秒，52 次載入、3,328 個合法請求、52 次非法輸入後重試，13 筆釋放後 handle 均為 65，Private Bytes 比首樣本最多增加 995,328 bytes。130 秒超時替身已回收，實際 CTRL_BREAK 定向取消後四項待清理計數均為零，重試成功。這些是有限測試，不代表長期使用保證。
- 短測載入中位 155.41 ms，首請求 446.97、暖請求 437.09 tokens/s，口徑同下節。僅供開發比較。開發環境曾漏啟用 Cargo、獨立 target 測例缺對應 models；已分別啟用工作環境、在隔離測試根放置驗過雜湊的三檔後重跑通過。

## v0.1.30 CPU 基準與續跑

本次合併 v0.1.27–30 的工作，未另發中間版。`test tiny plan` 增加固定九節點預檢；實際排程由開發用 [phase1.py](../tests/phase1.py) 完成。正式推論不呼叫 Python。**不把已知失敗視為容許差異。** 兩種選列分開比較，原生出現數值差異時仍要執行穩定組。以 v0.1.26 已封存的兩份報告為分類基準，依完整差異紀錄（檔名、路徑、欄位、首差位置、數值及錯誤數等）逐筆計重複次數，不只比失敗數；已知、新增、消失分別統計。無論是否已知，當次有數值差異仍回 1。

### 重跑條件

同一 Windows CPU 開發機、固定三檔、下節 K06/Y12 來源與外部環境，以及 `%LOCALAPPDATA%/LayerFerry/v0126-k06-01/verified/{native,stable}.json`。分類基準不是生成參考的輸入。需在專案根目錄以既有 `.local/activate.ps1` 啟用 Rust 1.99.1，建置正式 CPU 版及測速用 Rust example。正式 EXE 選用本次驗收時的同一份，重新建置後須另開批次。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$job = Join-Path $base ('p1-' + [guid]::NewGuid().ToString('N').Substring(0,10))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
cargo build --release --frozen --no-default-features --example cpu_baseline
if ($LASTEXITCODE) { throw 'benchmark build' }
& $py -I tools/portable.py --out "$job/package"
if ($LASTEXITCODE) { throw 'CPU release build' }
& $py -I tests/test_phase1.py
if ($LASTEXITCODE) { throw 'unit tests' }
& $py -I tests/phase1.py --prepare --out "$job/refs"
if ($LASTEXITCODE) { throw 'reference checkpoint' }
$pin = Read-Host 'CHECKPOINT SHA-256'
& $py -I tests/phase1.py --resume "$job/refs" --pin $pin --out "$job/candidate"
$code = $LASTEXITCODE
if ($code -notin 0,1) { throw 'incomplete run' }
$resultPin = Read-Host 'candidate batch SHA-256'
& $py -I tests/phase1.py --audit --out "$job/candidate" --pin $resultPin
if ($LASTEXITCODE -ne $code) { throw 'unexpected audit result' }
if ($code) { throw 'numerical failure retained' }
```

### 邊界

`--prepare` 實際跑 T00 雙驗、P1、短例對照、雙環境兩種長例重建及末列交叉檢查。完成後另存終端機提供的外部摘要。`--resume` 只引用完整通過的參考批次，驗執行檔、腳本、環境識別、模型、證據清冊與 T00 撤銷紀錄，使用全新輸出。原批次移動、損毀、未封存、已失敗或條件改變時不可重用。中斷在參考批次完成前須整批重跑；中斷在候選階段須從已驗證的參考批次重新開始，不是 token 級恢復。`--audit` 唯讀，也檢查父批次；失敗報告驗封成功仍回 1。無完整報告不算通過。這是開發機的批次續跑，不是完整 Z11/K17。尚未實作 OS 級隔離、整棵程序樹回收及即時硬配額。CUDA 入場採保守判定，尚未完成的規格關卡列為阻擋項，不會由測速數字自動解除。

### 批次封存格式 v2

封存時把原始目錄的解析後絕對路徑、裝置與目錄 ID 一起納入外部摘要。`--resume` 和 `--audit` 驗證原件及其父批次；移動、異地複製、換掉原路徑的目錄或使用撤銷前的副本都不可沿用。舊封存沒有位置資訊，僅供歷史查閱，不可補簽；請用 `--prepare` 另開新目錄重建。本節下方效能與數值結果為修正前的 v0.1.30 實測，未用來驗證新版封存。重測：`& $py -I tests/test_phase1.py`，另以副本和原摘要測試續跑及複查，兩者應回 4。

### 本機基準與入場判定

2026-12-22，Windows 10 19045 x64、雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能、固定 Tiny 隨機權重、CPU FP32。未關閉其他服務、未固定核心；數值是本機觀察，不是跨機效能門檻。CLI SHA-256 `c4d992d6961871f950adb78979a5c7de6353cf039b14fd302ebabc3f7150b551`；Rust example `566764d15da0e9b370a883cbf4537f973859061e899cb2ef1e33c91eafee32df`。

- `cpu_baseline` 以三個不同程序各載入一次，對 `[42]` 生成 32 個 ID，再用同一組權重與空序列重跑，六筆 ID 均與 CLI 一致。模型載入中位 153.51 ms；不含載入、輸出及啟動的首請求中位 436.97 tokens/s，同程序第二次 448.78 tokens/s。不是清空 OS 快取、純 decode 或正式模型效能。
- 另用 CLI 啟動三次，`--chunk-size 512 --max-new-tokens 128`，輸入封存 `long-decode-127.npz` 的 4,096 個 prompt IDs，未輸出 trace 或完整 logits。以父程序 `perf_counter_ns` 包住啟動至取得完整輸出，20.863、20.018、20.254 秒；三次 128 IDs 完全一致。計時包含載入及前綴，與短測口徑不同。
- 參考批有 337 檔；兩套離線環境分別通過兩組各 50 個末列比對。另啟程序從封存參考續跑：穩定 50/50、原生 48/50。2052 和 2053 共 78 處與 v0.1.26 完全相同，新增 0；首差為 2052 的 A 路 logits[2]。兩份報告與另跑的正式 CLI 比對報告逐 byte 一致。候選批和重查皆回 1，沒有改寫原生結果。
- 未封批、錯誤摘要、失敗父批及遭修改的報告副本皆回 4。Rust 114、Python 154。CUDA 入場未通過；除數值差異外還有 T00 故障時序、Y03、系統隔離、Y07 與狀態覆蓋複核、完整 Rust 驅動及 T09。

## v0.1.26 K06 短例驅動

`test tiny plan --suite ABS` 是 Rust 唯讀預檢，僅回 `PLAN_ONLY` 和原件摘要，不啟動程序、不驗檔、不授予通過。只接受 K06 CPU short v1 的固定 schema 2 四節點圖；未知欄、重複鍵、跳過依賴、注入、變更重複次數或外部程式均拒絕。T00 `verify` 仍只收 schema 1。

[開發測試驅動](../tests/k06_cpu.py)使用受信任的本機 checkout、CPU release 執行檔和外部 `ref312`、`y12-A-01`、`y12-B-01`、`v0116-head-01/native`。不從清單載入程式。需有下節離線環境、封存參考及固定三檔，從專案根執行。ZIP 只有預檢與原有命令，不含 Python 驅動。

```powershell
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$exe = 'target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe'
$job = Join-Path $base ('k06-' + [guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/k06_cpu.py --init --suite "$job/plan.json"
if ($LASTEXITCODE) { throw 'init' }
& $exe test tiny plan --suite "$job/plan.json"
if ($LASTEXITCODE) { throw 'plan' }
& $py -I tests/k06_cpu.py --suite "$job/plan.json" --out "$job/run"
if ($LASTEXITCODE) { throw 'inspect run logs' }
# $pin 使用上一步 receipt 行的摘要，獨立保存；不要從待查報告自行推定。
$pin = Read-Host 'receipt SHA-256'
& $py -I tests/k06_cpu.py --out "$job/run" --recheck $pin
if ($LASTEXITCODE) { throw 'receipt' }
```

流程：兩個 T00 獨立批次 → P1 合成 → 兩環境各 31 個原生短例 → 正式 CLI 逐例比對。`result.json` 記輸入、逐站退出碼、首差及證據摘要；沒有終態不可算通過。重查需要同一 exe，重讀檔案清冊與 T00 撤銷標記，不重跑推論。退出 1 為已確認比對差異、2 為無效計畫或參數、3 為外層逾時、4 為執行或證據錯誤。限 900000 ms、536870912 bytes；分段檢查，非 OS 硬配額，未實作整個子程序樹回收、完整 Z11 續跑或 Rust 原生排程。

2026-12-22 Windows x64 雙 Xeon E5-2697 v4，固定 Tiny、Rust 1.99.1 release CPU `b2bc2c0f3e0d2e8bc32d95c8fa7e505fe615a975e6bb2c6c8d812be981e501d9`。短例 31/31，最大 logits 絕對差 7.46e-8 以內。107 項證據重查成功，副本改一 byte 或給錯摘要回 4；15 個無效 CLI 測試回 2。另跑 FP32 原生 48/50、穩定 50/50，2052、2053 共 78 處差異與前版相同。Rust 113、Python 144。短例不取代 T01/T02 完整驗收。

## v0.1.25 Y12 長序列重建

沿用下節兩個獨立安裝的環境，另開輸出目錄。`$py` 是已有 NumPy 的參考環境，`$a`、`$b` 為兩個含 `venv` 的安裝根目錄。`$refs` 指向封存 native、stable 的共同父目錄。範例採本次外部目錄名稱。

```powershell
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$a = "$base/y12-A-01"
$b = "$base/y12-B-01"
$refs = "$base/v0116-head-01"
$job = Join-Path $base ('long-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_offline_env.py
if ($LASTEXITCODE) { throw 'unit tests' }
foreach ($mode in 'native','stable') {
    & $py -I tests/reference/offline_replay.py $a $b "$refs/$mode" "$job/$mode" --mode $mode
    if ($LASTEXITCODE) { throw "replay $mode" }
    foreach ($side in 'a','b') {
        & $py -I tests/reference/check_offline_long.py "$job/$mode/$side/$mode" $mode "$job/$side-$mode.json"
        if ($LASTEXITCODE) { throw "last row $mode $side" }
    }
}
```

2026-12-22 Windows x64 雙 Xeon E5-2697 v4，Tiny 固定三檔、FP32、上游 CPU 單執行緒。兩環境各自重建兩種選列，各 50 份 NPZ 與原封存逐檔相符。每個檢查點核對完整前綴與快取末列各 61 欄；選列去除 -1 後依位置比，專家 ID 不改序。4,096 輸入分塊 512，快取生成 128 個 ID；只在最後一次重算完整 4,223 個已處理 token，預測 77697。不是每一步冷重算或完整快取狀態資格。生成時若捕捉到受監看的 Python 連線事件，即使程式吞例外也拒收；不等於 OS 斷網。

另用 Rust 1.99.1 release CPU `1a314448dd844ef31e73b55ebe6a61fa7f43882438ee6994e0a4cf462dad6157` 對照同摘要的封存參考，長生成兩組皆通過，末列 logits 最大絕對差原生 4.03e-7 以內、穩定 3.73e-8 以內。原生整體仍為 48/50（2052、2053 共 78 處差異），穩定 50/50。Rust 112、Python 140；不取代 Y03、Y11 或 K06。

## v0.1.24 Y12 離線重建

僅供開發驗收，不是 Rust 執行相依。[鎖檔](../tests/reference/requirements.lock)逐項固定 43 個套件（含 pip），[來源清單](../tests/reference/offline_sources.json)列 wheel 檔名、平台標籤、網址、建置工具、Python 安裝檔與原始碼摘要。材料置於專案外 `%LOCALAPPDATA%/LayerFerry/offline-y12-312-01`，只需 `wheels/`、`build-tools/`、`python-3.12.10-amd64.exe` 和 `transformers.zip`。勿把整個建置環境或套件上傳。單是 torch wheel 即超過 2 GiB，屬外部唯讀安裝來源，不是逐次驗收輸出。

來源：官方 Python 安裝檔的 Authenticode 簽章有效；PyPI wheel 對照版本 JSON，torch 對照官方 cu126 索引。Transformers 從既存 codeload ZIP 建置，核對 ZIP 摘要、提交註解及 modeling 原始碼，並非 Git checkout 驗 HEAD。在獨立 CPython 3.12.10 x64 建置環境固定 pip 25.0.1、setuptools 84.2.1、wheel 0.48.0、packaging 26.4，`SOURCE_DATE_EPOCH=1704067200`，以 `pip wheel --no-index --no-deps --no-build-isolation --use-pep517` 建輪。重裝用已封存的 wheel，重建 wheel 若雜湊不同不得直接沿用鎖檔。

[安裝器](../tests/reference/offline_env.py)先後核對安裝材料、新建 venv、`--no-index --require-hashes --only-binary=:all:`、`pip check` 和套件清冊。[雙環境重放](../tests/reference/offline_replay.py)用空 HF 快取、離線旗標、Python socket 稽核阻擋連線及 DNS，非作業系統斷網沙箱。從專案根目錄執行，`$previous` 必須是已核實的完整 native 參考，不是候選輸出。每次另開新目錄，兩份 venv 需另備磁碟空間。

```powershell
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$kit = Join-Path $base 'offline-y12-312-01'
$previous = Join-Path $base 'v0116-head-01/native'
$job = Join-Path $base ('y12-' + [guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
foreach ($n in 'a','b') {
    py -3.12 -I tests/reference/offline_env.py --kit $kit --dest "$job/$n"
    if ($LASTEXITCODE) { throw 'Install failed' }
}
py -3.12 -I tests/reference/offline_replay.py "$job/a" "$job/b" $previous "$job/proof"
if ($LASTEXITCODE) { throw 'Replay failed' }
```

2026-12-22 Windows x64 雙 Xeon E5-2697 v4，兩個全新環境清冊同為 `af68d1694eb9e331fc4122e5d104718222c03c9c76da947d6be495724117e678`。Tiny 無快取及快取短例共 31 份 NPZ，每個環境都和先前參考的摘要相同。未以新環境核發長例、原生 Y03 或 K06。另用 Rust 1.99.1 release CPU `ad95f613a0f74c5a75ad26811740ac2299e2aba238dfed488d15a442c079fac8` 重跑 FP32 對照，原生 48/50、穩定 50/50，與 v0.1.23 除 exe 摘要外相同。Rust 112、Python 134；未重做 Y11 雙選擇器比較。

## v0.1.23 P1 合成參考

[lf-p1-v1 公式](design/08-verification.md#2-可重建的-p1-小模型)使用 13 個固定 ID、4 層合成運算，不是 52 個模型。[生成器](../tests/reference/p1_ref.py)只從名稱與元素序號產生權重，不讀取 CSV 或 Rust 候選。[檢查器](../tests/reference/check_p1.py)驗證原有 CSV 的摘要、離散欄位與 117 個連續值，另封存含形狀、型別、位元的完整追蹤。FP64 及另一種 FP32 投影累加順序共用合成公式，屬算術交叉檢查，並非另一份獨立引擎。

```powershell
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
$job = Join-Path $env:LOCALAPPDATA ('lf-p1-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_p1.py
if ($LASTEXITCODE) { throw 'P1 unit tests failed' }
foreach ($name in 'reference','replay') {
    & $py -I tests/reference/check_p1.py --out (Join-Path $job $name)
    if ($LASTEXITCODE) { throw 'P1 mismatch' }
}
foreach ($file in 'reference.json','manifest.json','fp64.json','reduce.json','report.json') {
    if ((Get-FileHash "$job/reference/$file").Hash -ne (Get-FileHash "$job/replay/$file").Hash) { throw "Different $file" }
}
```

2026-12-22 Windows x64 雙 Xeon E5-2697 v4，CPython 3.12.10、NumPy 2.5.3，兩個獨立程序的五份輸出逐位元相同。`PASS 52 117 6`，報告 SHA-256 `d8191f6ffeadea32e0b06a10c8c22030385ad80a1db03faec233703087b22d0c`。CSV 最大絕對差 3.76e−6；完整追蹤各 15,168 個元素，FP64 最大差 2.44e−6、另一 FP32 累加順序 6.44e−6，未放寬容差。四種切法各自從空狀態起跑，分別測正常執行及在 3、8、12 丟棄未提交步再重送，16 組結果一致。這是合成狀態重放，不是程序崩潰恢復。

六個反例對照的是 CSV 第一個不符的零起算位置與層：合併四路 RMS、反轉卷積、整除配頭、交換專家權重各為 (0,0)，忽略分隔為 (3,1)，點積先相加再取正部為 (11,3)。不替代 Tiny Y07 或 CUDA。另以 Rust 1.99.1 release CPU `79c013f517f43b57b745c7169fe41872639d18e68b86e99caa4bcfa05a9ace3a` 跑 Tiny 回歸：Rust 112、Python 129（含 8 個 P1 單元測試），原生 48/50、穩定 50/50；除執行檔摘要外與 v0.1.22 相同。

## v0.1.22 S08-01 雙來源切換

**相同內容不等於相同檔案。** 只有 `layerferry.exe` 搭配有效 `layerferry.portable` 才能自動定位可攜根。改名後屬自訂位置，須明示根或模型目錄；`test tiny verify` 另須明示專案排除位置。指定來源失敗時不能回頭讀取其他副本。

- [測試專用探針](../src/storage/source_probe.rs)記錄目前同步執行緒進入 `win32::open_file` 的嘗試、模型租約與 `Lease::read_at` 讀取區間。不是作業系統全域 I/O 追蹤；正式 CLI 不含探針。
- [Rust 測試](../src/cli/source_tests.rs)先用固定 84 bytes 合成檔覆蓋開發版、可攜版、兩根、絕對位置及參數衝突。實檔另建立兩組暫存三檔，先核對檔案實體不同，再依 A、B、A、B 驗證；每次檢查取得三筆新租約、三檔連續讀至結尾、未選位置開檔與讀取均為零、結案計數與重新命名。原始模型庫不改動。
- [外部實測](../tests/check_sources.py)使用本次建置的 CPU exe，在不同工作目錄啟動。獨占鎖住未選根的三檔後驗另一根，反向選被鎖來源必須回分享衝突，不能拿另一份代替。每個明示目錄各用監看器驗兩遍。只更改臨時 B 的單一 byte，驗證拒絕、A 不受影響與復原後重讀。這是同機不同檔案，不是不同實體磁碟或 direct I/O 驗證。

在已啟用工具鏈、準備固定三檔的專案根目錄執行。請用新的短外部路徑；先封存測試執行檔，再建可攜版，避免 Cargo 重新連結。測試結束保留報告，移除臨時模型副本。

```powershell
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
$job = Join-Path $env:LOCALAPPDATA ('lf-s08-' + [guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --lib s08_ -- --include-ignored
if ($LASTEXITCODE) { throw 'S08 cases failed' }
$build = cargo test --release --frozen --no-default-features --lib --no-run --message-format=json
if ($LASTEXITCODE) { throw 'Test build failed' }
$bin = @($build | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.executable -and $_.profile.test })
if ($bin.Count -ne 1) { throw 'Ambiguous test executable' }
Copy-Item -LiteralPath $bin[0].executable -Destination "$job/lib-test.exe" -ErrorAction Stop
& $py -I tools/portable.py --out "$job/package"
if ($LASTEXITCODE) { throw 'Build failed' }
Copy-Item ./target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe "$job/layerferry.exe" -ErrorAction Stop
& $py -I tests/test_sources.py
if ($LASTEXITCODE) { throw 'Validator tests failed' }
& $py -I tests/check_sources.py "$job/layerferry.exe" "$job/lib-test.exe" "$job/pairs"
if ($LASTEXITCODE) { throw 'Source checks failed' }
```

2026-12-22 Windows x64 雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能，固定 Tiny Qwen4。正式 CPU CLI `6a03464d1bb170871ea59f104a4149b0a4ea9421665e5c20eeaf10c982419628`、測試執行檔 `aa6a33b53b19c9e29eb1a550f0b68b56313f0c2a285c13ca5cc7a9903edce98d`。實檔 `PASS 4 11 2`：四次測試圖驗檔每次 10,947,967 bytes（含兩份 JSON 與權重檔頭）、未選來源均零開檔零讀取；正式 CLI 十一種選路控制、兩組各兩次監看。v0.1.21 改名後仍能自選，v0.1.22 會拒絕。Rust 112、Python 121，ZIP 13 個情境通過。FP32 原生 48/50、穩定 50/50，與 v0.1.21 除 exe 摘要外相同。未重做 Y11 雙選擇器比較。

## v0.1.21 Windows CPU 可攜版

[封裝工具](../tools/portable.py)在已啟用 MSVC x64、rustup 及離線依賴的環境執行。先完成其他 Cargo 測試；本次建置單獨設定路徑映射、靜態 CRT 及符號清理，不改全域設定。普通 `cargo build` 可能重連結不同的 exe，不可用來代替 ZIP 內版本。Python 只負責封裝與驗收，正式推論為 Rust。

```powershell
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
$out = Join-Path $env:TEMP ('lf-zip-' + [guid]::NewGuid().ToString('N'))
& $py -I tests/test_portable.py
if ($LASTEXITCODE) { throw 'Packaging controls failed' }
& $py -I tools/portable.py --out $out
if ($LASTEXITCODE) { throw 'Portable build failed' }
$report = Get-Content -Raw (Join-Path $out 'report.json') | ConvertFrom-Json
$exe = Join-Path $out 'layerferry.exe'
Copy-Item ./target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe $exe -ErrorAction Stop
& $py -I tests/check_portable.py (Join-Path $out $report.zip) $exe
if ($LASTEXITCODE) { throw 'ZIP smoke failed' }
```

只交付 ZIP，不要轉發整個 `$out`。Git 索引路徑與 ZIP 內容分開核對。此批索引 161 項，不代表尚未提交的檔案已納入版本庫。ZIP 限 exe、單一 LF 結尾的標記和[公開說明](portable.txt)。前版 exe 有七處相依來源絕對路徑，本版未檢出；PE 直接匯入只有 kernel32.dll、ntdll.dll、api-ms-win-core-synch-l1-2-0.dll。GPU 尚未啟用。ZIP 不含模型，既有使用者可用 `--model-dir` 指向原目錄，不需複製或重新下載。

2026-12-22 Windows x64 雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能。ZIP `45a52ee23d8c519bc31fe064b1f19e513ce203be197e8c2a84a5adee30783169`，CLI `e47dc27c3c8496fdb12c81f9409a0e4eaa1973d2a65847d61054993cc570c246`。[解壓實測](../tests/check_portable.py)在不同工作目錄、含中文與空格的搬移路徑、子程序 PATH 僅 System32 下跑 13 個情境；使用臨時三檔副本後清除，沒有修改原始模型。含沒有模型、錯誤標記、拒絕 GPU、八步生成、四列與 3+1 末列完整分數比較。這是本機測試，不是乾淨 Windows 或跨磁碟驗收。Rust 109、Python 119；封裝 exe 對 v0.1.16 上游參考的 FP32 結果除 exe 摘要外與 v0.1.20 相同：原生 48/50、穩定 50/50。未重做 Y11 雙選擇器比較。

## v0.1.20 K04 內部取消

**只驗 `test tiny verify`，不是推論續跑。** 讀 schema 1 清單或 portable 標記時，保留取消與逾時，不再誤報成參數或來源路徑錯誤。三種時機分開判讀：

- 內層尚未啟動：取消外層 3、逾時外層 1，`inner_exit` 均為 null。錯清單和錯標記仍屬輸入錯誤。
- 驗檔中取消：`USER_CANCELLED`，內層 130、外層 3，清理後只封存 BLOCKED；`model_id` 和 inventory 為 null。這不是模型故障。
- 內層已成功、整批尚未發布：保留內層 0，外層取消回 3，不能把單次完成檔當作整批成功。已進入最終原子發布後不做逆轉。

[Rust 測試](../src/cli/cancel_tests.rs)用測試執行緒專屬檢查點，在清單、可攜標記、驗檔及兩個結案位置注入異常。`--lib diagnostics` 不會選到這個模組，請另跑下列命令。再到 Windows 主控台，以獨立 Python 測試程序執行[真實取消](../tests/check_cancel.py)。必須使用外部凍結的 CLI，且沒有其他讀者占用這組模型。`CTRL_BREAK_EVENT` 只送給新建的子程序群組，不廣播 Ctrl-C。若未觀察到 `.writer` 及權重租約，視為測試未完成，不能拿正常退出充數。

```powershell
cargo test --release --frozen --no-default-features --lib k04_ -- --include-ignored
if ($LASTEXITCODE) { throw 'K04 failed' }
cargo build --release --frozen --no-default-features --bin layerferry
if ($LASTEXITCODE) { throw 'Build failed' }
$job = Join-Path $env:TEMP ('lf-cancel-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path "$job/bin" -Force -ErrorAction Stop | Out-Null
$exe = Join-Path $job 'bin/layerferry.exe'
Copy-Item ./target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe $exe -ErrorAction Stop
$suite = Join-Path $job 'directory.json'
$data = [ordered]@{schema=1;scope='verify';profile='tiny-qwen4-v1';model_dir=(Resolve-Path ./models/Tiny-Qwen4).Path;inventory=(Resolve-Path ./docs/tiny-qwen4-tensors.csv).Path}
[IO.File]::WriteAllText($suite, ($data | ConvertTo-Json))
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
& $py -I tests/test_cancel.py
if ($LASTEXITCODE) { throw 'Receipt controls failed' }
& $py -I tests/check_cancel.py $exe $suite "$job/attempt"
if ($LASTEXITCODE) { throw 'Cancellation or retry failed' }
```

2026-12-22 Windows x64 雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能，Tiny Qwen4 固定三檔。CLI `2936e03a17df44d2c53ce373884da4a29b222fb07b7b0b4fd59f654f47cbd424`，三次訊號送出至程序退出並收完輸出分別約 62、79、78 ms（不是效能保證），四項清理均為零；清單、CSV、三個模型檔及寫入標記均可重新獨占開啟。三份 BLOCKED 與三份新 PASS 已核封。同步讀取在檢查點響應，不保證中斷卡住的系統呼叫。先前 v0.1.19 的執行中取消也能通過，這版修正的是前置與結案的錯誤分類。Rust 109、Python 113，FP32 沿用 v0.1.16 上游參考，原生 48/50、穩定 50/50，除執行檔摘要外均與 v0.1.19 報告相同。未重做 Y11 雙選擇器比對。驗封故障副本原本因 PowerShell 5.1 暫存路徑長達 261 字元而失敗，縮短測試目錄後八例通過，未改正式輸出鍵。

## v0.1.19 K04 外部逾時

[Windows 驗檔監督](../tests/verify-watch.ps1)從啟動前計時，並行讀取 stdout 與 stderr，不再無限等待輸出。到 130,000 ms 即不接受成功；只對本次建立的 Process 物件要求終止。退出確認和輸出收尾各另設 5,000 ms 等待上限，不延長驗檔額度。回條先獨占寫暫存檔再更名；未確認退出、超時、要求過終止、未收完輸出或啟動失敗都不能啟動第二批。舊回條缺少生命週期欄位，須用新版重跑，不能補寫。

從專案根目錄啟用 Rust 環境，依「本機驗檔」建立 `$suite`，以下用獨立的 [Rust 替身](../tests/support/timeout_child.rs)實際等待約 130 秒。替身只持有新目錄的 `.writer`，不讀權重，不連入正式 CLI。測試後另開目錄，用真實 CLI 驗證正常重跑。

```powershell
$probe = Join-Path $env:TEMP ('lf-k04-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $probe -ErrorAction Stop | Out-Null
$child = Join-Path $probe 'timeout_child.exe'
rustc --edition 2024 -D warnings tests/support/timeout_child.rs -o $child
if ($LASTEXITCODE) { throw 'Fixture build failed' }
./tests/test-timeout.ps1 -Fixture $child -Suite $suite
./tests/verify-regression.ps1 -Suite $suite
```

2026-12-22 Windows x64 雙 Xeon E5-2697 v4、PowerShell 5.1、Rust 1.99.1，Tiny Qwen4 CPU release 無預設功能。替身 PID 41420，執行中另開鎖檔收到分享衝突 32；總耗時 130,056 ms，退出碼 −1，確認退出且可重新獨占開檔，沒有完成檔或第二批。這不是 Rust 內部逾時碼，也未證明真實來源 I/O 排空或 Ctrl-C 路徑。正式 CLI `5b613971cbbf0a427bc62cf8e8ebfc49fa6962a2537381607bc4d9b6b6632996` 在新目錄三種選路各雙跑通過。Rust 106、Python 112，八個重新驗封副本情境。重用 v0.1.16 上游參考，FP32 原生 48/50、穩定 50/50，與 v0.1.18 報告除 exe 外相同。本版未重做 Y11 雙選擇器比對。

## v0.1.18 K02 中斷與撤銷

**範圍：T00 雙跑，不是推論狀態續跑。** [監看器](../tests/verify.ps1)記錄執行檔、清單及程序 stdout 的 SHA-256。[重新驗封](../tests/verify-recheck.ps1)同時持有兩次 `.writer` 的共享讀取權，再由[共用檢查](../tests/verify-seal.ps1)驗封。沿用前版的舊結果不足以補出當時的監督證據；請重建並以 **本版腳本** 取得新的一對。舊版回條沒有三個綁定欄，不能用新版讀者補認。

- `0`：兩批皆通過；`3`：寫入仍進行、程序回條缺失或指定了不符的清單／執行檔，不能認定成功，也不因此撤銷有效批次。
- `4`：已確認發布後的封存檢查失敗或已有撤銷決策。監督端以獨占新檔、Flush、同目錄不覆寫更名，在 `watch/t00-00N.revoked.json` 留下 suite、case、variant、batch、run 及 batch SHA-256。即使只留下 `.tmp` 也不放行。保留整個原目錄，另開新目錄重跑。PowerShell 監督端負責記錄；獨立 Python 讀者只讀，不代寫撤銷，失敗時為非零。

先依下方 v0.1.17 節建立 `$suite`、`$exe`、`$pair` 和 `$py`。在專案根目錄執行，先用同一份執行檔，不要在驗封途中重建：

```powershell
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./tests/verify-recheck.ps1 -Evidence $pair -Suite $suite -Exe $exe
if ($LASTEXITCODE) { throw 'Cannot accept pair' }
./tests/test-recheck.ps1 -Evidence $pair -Suite $suite -Exe $exe
& $py -I tests/test_audit_verify.py $pair $suite $exe
if ($LASTEXITCODE) { throw 'Reader tests failed' }
cargo test --release --frozen --no-default-features --lib k02_partial
```

[測試圖](../src/telemetry/writer/tests.rs)只在 `cfg(test)` 下打斷真實寫入流程：第一件落盤前、結果落盤後、單次封存後；另在整批發布前改壞結果，四種情形都沒有整批完成檔。寫入期間另一執行緒開啟標記回 Windows 分享衝突 32。這是確定性的錯誤注入，沒有殺掉外部程序。[七個副本情境](../tests/test-recheck.ps1)包括忙碌後重試、未確認批次、撤銷中斷、指定錯清單，以及結果、事件、整批清單分別變動並復原。最後三者復原後仍拒絕。僅涵蓋受信任本機監看目錄，沒有實作跨批相依撤銷、外部時限強制中斷或 K02 全部來源釋放時序。

2026-12-22，固定 Tiny Qwen4 三檔，Windows x64 雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能，正式 CLI SHA-256 `49aa866ff55874b87a34122d3193bbdbf15b9e757bea5f12e1de83c80db5d7c5`。Rust 106、Python 112 項通過。三種選路共六次仍為同一實體。重用 v0.1.16 上游參考，正式 FP32 原生 48/50、穩定 50/50，與 v0.1.17 報告除執行檔摘要外一致。未重做 Y11 雙選擇器比較。

## v0.1.17 T00 監看與 CPU 缺口

Windows PowerShell 5.1 將 `Start-Process` 的兩個輸出轉存時，等待後的 `ExitCode` 曾是 null，成功及錯誤命令都可重現。[監看器](../tests/verify.ps1)在等待前取得程序控制代碼；仍無法證明退出時拒絕，不能把 null 當 0。另核對標準輸出的整份 result 與封存結果、來源摘要、分類數及首差。第一次錯誤即停止，不補發下一批。

接續「本機驗檔」的 `$suite` 和 release 建置。先完成全部 Cargo 命令，以免重新連結改變執行檔。每次以新的 `Evidence` 資料夾為準。[回歸測試](../tests/verify-regression.ps1)只改記憶體中的回條與外部空清單；[離線核對](../tests/audit_verify.py)須在子程序退出後使用，需 CPython 3.12，無第三方套件。另有[暫存副本損毀測試](../tests/test_audit_verify.py)。

```powershell
$exe = (Resolve-Path ./target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe).Path
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
$lines = @(./tests/verify-regression.ps1 -Suite $suite)
$lines
if ($lines[0] -notmatch '^Evidence (.+)$') { throw 'No evidence directory' }
$pair = $Matches[1]
& $py -I tests/audit_verify.py $pair $suite $exe
if ($LASTEXITCODE) { throw 'Invalid T00 pair' }
& $py -I tests/test_audit_verify.py $pair $suite $exe
if ($LASTEXITCODE) { throw 'Reader regression' }
```

2026-12-22 實測 Windows x64 雙 Xeon E5-2697 v4，Rust 1.99.1，Tiny Qwen4 固定三檔，release 無預設功能，CLI SHA-256 `a23b7182a012607754e87073edf87606abb004cd35da2006ce826f8ab8b09927`。預設根、明示 `-ModelsRoot`、絕對 `model_dir` 各驗兩次，六個 run 與 batch 均不同、suite_id 相同。每次 398 筆連續覆蓋 10,891,912 bytes，四項清理計數均為 0。八種矛盾回條均拒絕；無效清單退出 2，無第二批。`cargo tree` 與 `dumpbin /dependents` 未見 CUDA、Python 或外部推論引擎。Rust 105、Python 106 加離線讀者 4 項。使用 v0.1.16 已封存的上游參考重跑正式 FP32，兩份比較報告除 exe 外不變：原生 48/50（2052、2053），穩定 50/50。沒有重新跑 Y11 雙選擇器比較。

### CPU 放行缺口（對照 K05、K06、Y14）

- T00：以上三種選路使用同一實體，並非跨位置。另缺 K02 發布中斷、同時讀者和撤銷、K04 外部逾時隔離、S08-10 封裝實物等驗證。離線讀者不取代並行租約或撤銷機制。
- T01：schema 1 只處理驗檔。K06 schema 2 驅動、Y12 離線重建、合成 52 列和六負例、未修改原生 Y03 長例仍未放行。穩定組不能代替原生參考資格。
- T02：`tiny_stops` 已驗兩個停止 ID 各在 1、4、8 步注入和無停止；QSA 已有尾鍵順序及錯誤回滾。仍需核對 Y06 每個執行視圖的來源、步幅和存活區間，Y07 故障矩陣、Z07 原生有效尾鍵匯入、四短一長全列及 T09 必要格與重跑。未核發 CPU 完成或 CUDA 放行。

## v0.1.16 Y07 LM Head

[輸出投影](../src/qwen4/output.rs)要求 `lm_head.weight` 恰為 248,320 × 8。少一個元素、少一整列或多出資料都會被拒絕，不讓切片捨棄尾數。逐項檢查輸出後才寫入追蹤的 hidden；非有限值回報第一個出錯的詞彙 ID。

- [獨立參考](../tests/reference/head_ref.py)用上游無快取 CPU 跑 `[42,59,76,93]` 的四列末端 HC 輸入，另加四列 F08 和全零一列。從固定權重以 NumPy FP32 重算，另核對上游及 FP64。[Rust 測試](../src/runtime/executor/diagnostics/head.rs)先注入 8 維 hidden，再從 32 維 HC 輸入串接。兩種模式共用 9 列，各比 2,234,880 個分數；argmax 精確一致，最大絕對差分別 `2.24e−8`、`2.98e−8`。全零同分選 ID 0。
- [比對器](../tests/reference/check_head.py)另查 248044 和 248046 的分數。錯換嵌入權重首差為第 0 列 logits 的 ID 0，誤用前列首差為第 3 列 hidden 的通道 0，並核對兩種錯法的完整結果。只在記憶體內換測試權重，讓兩個停止 ID 分別勝出或並列；真實取最大值時並列選 248044。觀察模式不生成，生成上限 1、3 時都以 eos 停止。這不是自然生成案例。另以最後一個詞彙分數溢位驗整票回滾、重試與冷重算。
- [正式 CLI](../tests/reference/check_head_cli.py)另外執行四個前綴、共八次。每次比該前綴末列的完整詞彙，最大絕對差 `6.71e−8`，下一個 ID 依序是 14510、121196、35036、247657。相同前綴不同切法的 hidden 與分數轉回 FP32 後逐位元相同。
- 2026-12-22，Tiny Qwen4，Windows x64 雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能、上游單執行緒 CPU。CLI SHA-256 `ee5646461c6639dcdd60520754bf0e857a70ca1c5aa996bb3b7679ae29b5015a`，測試執行檔 `b74e08c332eb936500e84f48861342512e7e28f727d1c2ccfe2c68205a8ed649`。Rust 105、Python 106 項通過。原生 FP32 48/50、Y11 256/261，與 v0.1.15 相同；穩定組 50/50、261/261。Y07 主要算子有 CPU 證據，不等於 T02 整體放行。

從專案根目錄重跑以下命令。測試圖預期 `PASS 9 2234880`，完成所有 Cargo 測試後再建正式執行檔核對，預期 `PASS 4 8`。

```powershell
. ./.local/activate.ps1
$env:HF_HUB_OFFLINE = '1'
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $base 'ref312/Scripts/python.exe'
$job = Join-Path $base ('head-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_head.py
if ($LASTEXITCODE) { throw 'LM head unit tests failed' }
$proof = & $py -I tests/reference/head_ref.py --out "$job/reference"
if ($LASTEXITCODE) { throw 'LM head reference failed' }
$digest = @($proof)[-1].Trim()
if ($digest -cnotmatch '^[a-f0-9]{64}$') { throw 'Missing LM head reference digest' }
cargo test --release --frozen --no-default-features --lib y07_head -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust LM head tests failed' }
& $py -I tests/reference/check_head.py --reference "$job/reference" --sha256 $digest --out "$job/candidate"
if ($LASTEXITCODE) { throw 'LM head candidate failed' }
cargo build --release --frozen --no-default-features --bin layerferry
if ($LASTEXITCODE) { throw 'CLI build failed' }
$exe = Join-Path $job 'layerferry.exe'
Copy-Item -LiteralPath 'target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe' -Destination $exe -ErrorAction Stop
& $py -I tests/reference/check_head_cli.py --exe $exe --reference "$job/reference" --sha256 $digest --out "$job/cli"
if ($LASTEXITCODE) { throw 'CLI head check failed' }
```

## v0.1.15 Y07 PLE

[RAM 查表與門控](../src/qwen4/ple.rs)消耗前驗 128 片各 72 個 BF16 的表長；有效查詢範圍是前 9,186 列。合法 0 保留，248046 不切前文，248044 只切下一筆查表歷史，不清除卷積。每路得分非有限時在 sigmoid 前拒絕，另檢查 SiLU 前的卷積值及加回主幹的輸出。

[獨立參考](../tests/reference/ple_ref.py)從固定三檔重建頭序及 FP32 計算，另做 FP64 核對。用上游無快取輸入和 F08 合成輸入各跑 `[7,0,42,248046,11,248044,0,248319,9,42]`。上游組同時核對查詢列、嵌入、投影、正規化、門控後向量與第 1 層注意力 HC 入口。`[7,0,42]` 的 16 頭按序串接成 32 bytes，SHA-256 `d491a55fd6cf8d704fb47e8a6f986722e372c6b0b38817a9bef691b30c6469af`。

- [測試探針](../src/qwen4/ple/probe.rs)單站使用前一列凍結的九列卷積輸入；串接使用 Rust 自己產生的歷史。兩組各 10 列，共 20 列，16 個欄位。整段、9+1、3+3+4 的每列紀錄一致，並核對保存的是正規化後的 U。全部欄位最大絕對差 `3.58e−7`，主幹輸出最大絕對差 `5.96e−8`。列號與 BF16 精確比對，浮點容差未放寬。
- [比對器](../tests/reference/check_ple_stages.py)在兩組分別驗換片和誤用 0。對調記憶體內第 0、1 片，首差為零起算第 0 列 `bits`；把 0 誤當分隔，首差在第 1 列 `window`。另於[完整圖測試](../src/runtime/executor/diagnostics/ple.rs)截短表長、污染卷積，拒絕後狀態不變，重送與冷重算一致。固定模型檔未改動。
- 2026-12-22，Tiny Qwen4，Windows x64 雙 Xeon E5-2697 v4，Rust 1.99.1 release 無預設功能，上游單執行緒 CPU。CLI SHA-256 `f51da516385366168e8b8d11cb8ef0b3738dc1493efcd139c0188bb1dd8949b6`，測試執行檔 `bacdf307f8da32bf753f11ad0117734a62cf13af3208f1c521fe6d4ad6ce9b5c`。Rust、Python 各 100 項通過；原生 FP32 48/50、Y11 256/261，穩定組 50/50、261/261。Y11 追蹤增加 `window`、`rows`、`raw_key`、`pre`，重跑並僅從比對副本移除這四欄後，261 筆完整序列化資料的摘要全數吻合 v0.1.14，舊報告未覆寫。

以下命令從專案根目錄重跑。`PASS 8 4` 表示兩種來源各四種正常跑法、兩種故障。僅驗 RAM 表，不代表已完成磁碟查表。

```powershell
. ./.local/activate.ps1
$env:HF_HUB_OFFLINE = '1'
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $base 'ref312/Scripts/python.exe'
$job = Join-Path $base ('ple-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_ple_stages.py
if ($LASTEXITCODE) { throw 'PLE unit tests failed' }
$proof = & $py -I tests/reference/ple_ref.py --out "$job/reference"
if ($LASTEXITCODE) { throw 'PLE reference failed' }
$digest = @($proof)[-1].Trim()
if ($digest -cnotmatch '^[a-f0-9]{64}$') { throw 'Missing PLE reference digest' }
cargo test --release --frozen --no-default-features --lib y07_ple -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust PLE tests failed' }
& $py -I tests/reference/check_ple_stages.py --reference "$job/reference" --sha256 $digest --out "$job/candidate"
if ($LASTEXITCODE) { throw 'PLE candidate failed' }
```

## v0.1.14 Y07 MoE

[獨立參考](../tests/reference/moe_ref.py)在上游 CPU 無快取執行 `[42,59,76,93]`，取八層 MLP 輸入，另加每層四列 F08。從固定 BF16 權重以 NumPy FP32 重算，不讀 Rust 輸出；實際輸入另比上游前八名、權重與輸出。輔助 FP64 固定 FP32 選出的專家，只核對算術。

- [Rust 探針](../src/qwen4/moe/probe.rs)與[比對器](../tests/reference/check_moe_stages.py)分開跑凍結輸入和 MoE 內部串接。逐列驗 32 個 logits、全體機率、前九名順序、入選八項機率及共同分母、重算權重。兩組機率和各驗 1，分母必須有限且正。前九名比 ID，不能用容差換名次。
- gate、up、SiLU 乘積、down 各有九列，前八列按路由槽序，末列是共享專家，不是第九名。另比共享閘門原值、sigmoid、加權共享結果、路由合計與最終輸出。串接與實際 `forward` 的結果、八個槽位及共享分支直接核對。
- 這 64 組輸入命中 229 種「層、專家」配對。[額外合成組](../tests/reference/moe_coverage.py)只用獨立路由器，在 256 個八維正負一向量中，每層逐次取能涵蓋最多未選專家的向量，同數取大遮罩。每層取八列，Rust 自行選路的串接結果八層各命中 32 位。這表示各專家都被測過，不代表測過所有路由組合或真實對話分布。
- 每組 64 例、每模式 233,216 個元素。主組和額外組串接最終輸出最大絕對差分別為 `6.55e−11`、`2.04e−10`，逐元素允差仍為 `1e−5 + 1e−5 × abs(ref)`。獨立重跑兩組參考與候選檔逐位元相同。
- 對串接紀錄故意漏除分母、交換 gate/up、共享加兩次，八層共 24 個比對器負例分別先差在 weights、gate、output。另在 Rust 單站注入把每層一列共享倍率歸零，只有該列 shared 改變。這和實際故障回滾分開計算。
- [CPU 專家](../src/cpu/moe.rs)檢查投影與乘積；[圖層](../src/qwen4/moe.rs)在 sigmoid 前攔截共享閘門溢位，合併也查有限值。人工測試先提交 42，再處理 `[59,76]`，第二列第 7 層故意換成極端共享權重和全一輸入，確認整票回滾，乾淨重試與從頭計算狀態一致。

2026-12-22，Tiny Qwen4、Windows x64 雙 Xeon E5-2697 v4、上游單執行緒 CPU、Rust 1.99.1 release 無預設功能。正式 CLI SHA-256 `47a7598f94cd5ed8a4fdb7a79db366daf85cdeb8ea4224deacb5b685472ab78c`，測試執行檔 `821652f1698536faad51cce154c84864c2ec1a98c0abd95b505a927b80e3ecf2`。Rust 96、Python 92 項通過。原生 FP32 48/50、Y11 測試圖 256/261，與 v0.1.13 相同；穩定組各 50/50、261/261。不是 CUDA 或正式 GGUF 驗收。

在已準備三檔與隔離環境的專案根目錄執行。主組預期 `PASS 64 24`，額外組兩種模式均要八層各 32。單跑 Cargo 不會載入獨立參考。

```powershell
. ./.local/activate.ps1
$env:HF_HUB_OFFLINE = '1'
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $base 'ref312/Scripts/python.exe'
$job = Join-Path $base ('moe-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_moe_stages.py
if ($LASTEXITCODE) { throw 'MoE unit tests failed' }
$proof = & $py -I tests/reference/moe_ref.py --out "$job/reference"
if ($LASTEXITCODE) { throw 'MoE reference failed' }
$digest = @($proof)[-1].Trim()
if ($digest -cnotmatch '^[a-f0-9]{64}$') { throw 'Missing MoE reference digest' }
cargo test --release --frozen --no-default-features --lib y07_moe -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust MoE tests failed' }
& $py -I tests/reference/check_moe_stages.py --reference "$job/reference" --sha256 $digest --out "$job/candidate"
if ($LASTEXITCODE) { throw 'MoE candidate failed' }
& $py -I tests/reference/moe_coverage.py --out "$job/sign"
if ($LASTEXITCODE) { throw 'MoE coverage failed' }
```

## v0.1.13 Y07 HC

[四路混合](../src/qwen4/hc.rs)先逐路正規化，再將 32 維投影到 4 維，除以 4 後做 SiLU，升回 32 維後做 sigmoid。四路加權平均產生 8 維分支輸入。殘差注入使用另一組投影，門為 `2 × sigmoid(raw / 4)`；加回的是原始四路輸入，不是正規化向量。末端混合沒有注入門。

[獨立參考](../tests/reference/hc_ref.py)從上游無快取執行 `[42,59,76,93]` 取得各站原始輸入、注意力與 MLP 分支輸出；從權重重算 FP32 各站，另核 FP64、上游混合值、注入門與殘差。每站另加 F08 單路非零四例和四路全開一例。八層各兩站加末端共 17 站，每站 9 例。[比對器](../tests/reference/check_hc.py)驗證凍結摘要與測試執行檔，使用[測試探針](../src/qwen4/hc/probe.rs)分開跑單站注入和 HC 內部串接。兩者共用 153 組輸入；串接不是從頭獨立重算注意力與專家。預設逐元素容差 `1e−5 + 1e−5 × abs(ref)`。

- 單站與串接各驗 22,896 個元素，最大絕對差均為 `2.3842e−7`。16 處分支門歸零後只有該筆殘差變為原始輸入；末端混合係數歸零後只有該筆混合輸出變為零。重建參考、兩模式、干預結果與報告均逐位元相同。
- 有限投影值累加溢位時，sigmoid 原本可能把無限值變回有限的門。現在 down、up、inject 在非線性前檢查，混合結果也檢查。人工故障測試先提交 42，再於 `[59,93]` 第二列觸發 `row 2 layer 0: HC inject channel 0`，確認整票回滾，換回完好圖重送後與冷重算狀態一致。未改模型檔。
- 2026-12-22，固定 Tiny Qwen4，Windows x64 雙 Xeon E5-2697 v4、Rust 1.99.1 release 無預設功能、上游 CPU 單執行緒。CLI SHA-256 `40979ef92a4c80dfc4bbc4d46a1b4290de3adb091dc34b34a025b6b203416bca`，探針執行檔 `70c3296aabdb5220ebd5919ffb17a7a910fabc27fbbae982781cf2e6e6d10456`。Rust 92 項、Python 85 項通過。與 v0.1.12 相比原生 FP32 48/50、Y11 256/261 的差異不變，穩定組分別 50/50、261/261。

從專案根目錄執行，最後一步應回 `PASS 153 17`。單跑 Cargo 不含外部數值對照。

```powershell
. ./.local/activate.ps1
$env:HF_HUB_OFFLINE = '1'
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $base 'ref312/Scripts/python.exe'
$job = Join-Path $base ('hc-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_hc.py
if ($LASTEXITCODE) { throw 'HC unit tests failed' }
$proof = & $py -I tests/reference/hc_ref.py --out "$job/reference"
if ($LASTEXITCODE) { throw 'HC reference failed' }
$digest = @($proof)[-1].Trim()
if ($digest -cnotmatch '^[a-f0-9]{64}$') { throw 'Missing HC digest' }
cargo test --release --frozen --no-default-features --lib y07_hc -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust HC tests failed' }
& $py -I tests/reference/check_hc.py --reference "$job/reference" --sha256 $digest --out "$job/candidate"
if ($LASTEXITCODE) { throw 'HC candidate failed' }
```

## v0.1.12 QSA 同分選列

[CPU 選列](../src/cpu/qsa.rs)拒絕非有限分數，有限分數由高到低，數值相同取較小的組號。舊版 `total_cmp` 區分正負零，人工反例會讓第 512 組擠掉第 511 組；現在先比數值是否相等。相差一個 FP32 刻度仍按分數決定。這項修正並非七例失敗的原因，固定模型改前改後的整圖比較結果相同。

[上游對照](../tests/reference/native_ties.py)先跑原生 top-k，只交換分界上完全同分的組，保留其他槽位。這是第三種測試，不是更換 PyTorch、修改模型或新增正式 CLI 模式。參考檔只用來比較，不提供任何選列答案。

- FP32 與 Y11 在 2,052、2,053 各檢查無快取及分段兩條路徑，與原生的首差都在第 3 層選列。另驗 Y11 固定續段 128 步；最後一次同分交換在提示前綴 2,503，續段本身沒交換。4,132、4,191、4,220 的首差都在第 7 層，來自先前選區對歷史的影響，不能把當步也說成同分。
- 136 筆觀察的 61 欄均符合穩定組，完整詞彙分數最大絕對差 0。重跑 `control.json` 逐位元一致。這些是上游對照，非 136 個新 Rust 案例。
- [快取對照](../tests/reference/check_tie_cache.py)從空狀態重算 256、257、2,051、2,052、4,096、4,223，和原票、另外切票各比較一次。12 次均通過，其中 8 次在票尾也核對狀態，票內只比當列。未修改的原生 Y03 長例仍未取得參考資格。
- 2026-12-22，固定 Tiny、Windows x64 雙 Xeon E5-2697 v4、單執行緒上游 CPU，Rust 1.99.1 release 無預設功能。正式 CLI FP32 原生 48/50，Y11 測試圖原生 256/261，兩個比較仍回 1；穩定組 50/50、261/261。Rust 89、Python 79 項通過。CLI、測試執行檔和資料摘要見[開發紀錄](../MEMORY.md)所列清單。

以下從專案根目錄重跑。`$fp` 應含按獨立對照流程產生的 `native`、`stable`，`$q8` 含 `q8-native`、`q8-stable`；範例使用本機留存路徑。

```powershell
. ./.local/activate.ps1
$env:HF_HUB_OFFLINE = '1'
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $base 'ref312/Scripts/python.exe'
$fp = Join-Path $base 'v0112-native-01'
$q8 = Join-Path $base 'v015-y11-long-01'
$job = Join-Path $base ('ties-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --lib native_numeric_ties
if ($LASTEXITCODE) { throw 'Rust tie test failed' }
& $py -I tests/reference/test_native_ties.py
if ($LASTEXITCODE) { throw 'Tie unit tests failed' }
& $py -I tests/reference/native_ties.py --fp $fp --q8 $q8 --out "$job/control"
if ($LASTEXITCODE) { throw 'Unexpected tie differences' }
& $py -I tests/reference/check_tie_cache.py --out "$job/cache"
if ($LASTEXITCODE) { throw 'Cache mismatch' }
```

預期分別看到 `PASS 136` 和 `PASS 12 8`。第一項也要求原生差異清單吻合，若上游行為改變須先調查，不得覆寫舊參考。

## v0.1.11 Y07 Embedding 與 RMSNorm

### 查表、分組與回滾

- [嵌入查表](../src/qwen4/forward.rs)先驗 ID 和 `248320 × 8` 的完整布局，再將整個 8 維向量複製到四路 HC。正式 CLI 以單一 ID、`--max-new-tokens 0 --trace` 分別試 0、42、248319，均完成一次 forward；248320 在輸入檢查即回 `INPUT/OPTION_CONFLICT`、`--ids`、結束碼 2。CLI 不會印出原始嵌入；四路向量本身由測試圖驗證。
- [RMSNorm 依張量角色載入](../src/qwen4/norm.rs)，不能從維度或權重值推測規則。HC 和 PLE 的 32 維分四組、每組 8 維；QSA 的 Q/K 每頭 64 維，索引 Q/K 每頭 128 維，這些都用 `γ = 1 + w`。GDN 每頭 32 維，直接用 `γ = w`，之後才乘 `sigmoid(z)`。分組輸出為 `x × reciprocal(sqrt(mean(x²) + 1e−6)) × γ`。
- [CPU 核心](../src/cpu/elementwise.rs)在取倒數前檢查平方和，之後檢查輸出。舊版遇到有限大值時，平方和可能變成 Inf，倒數為 0，最後看似得到正常的零向量。[故障測例](../src/runtime/executor/diagnostics/norm.rs)在末端 HC 的 `x[17]` 放 `1e25`，必須在零起算第 2 組回 `NONFINITE`，不發布隱向量。
- 先提交 `[0,42,248319]`，第 4 列分別測越界 ID、嵌入大值和表尾缺一個元素。每次拒絕後都對照已提交狀態，再用完好的圖重送 42，與從頭跑 `[0,42,248319,42]` 的狀態相同。這些故障只改測試圖記憶體，沒有改模型檔，亦不表示正常的 Tiny 輸入會觸發溢位。

### 參考和覆蓋範圍

[獨立參考](../tests/reference/norm_ref.py)用上游無快取 FP32 執行 `[42,59,76,93]`，凍結全部 34 站的輸入與原始權重。用 NumPy 重算 γ 和輸出，逐組另以 FP64 核對；GDN 與上游對照時補乘實際閘門。索引 K 在累積四列時才觸發，第一次呼叫對應位置 3，不能標為位置 0。

[比對器](../tests/reference/check_norm.py)先驗來源、模型、環境及參考摘要，然後只送凍結的輸入和合成用的原始權重，不送期望輸出或有效 γ。[Rust 測試探針](../src/qwen4/norm/probe.rs)先逐站注入，再從空狀態按相同四個 ID 執行真正的圖，每列都做末端投影。`isolated` 對照各站正規化結果，`chain_x`、`chain_y` 對照串接時每站的輸入和輸出。GDN 這裡觀察乘閘門前的結果，實際閘門與遞迴另見 [GDN 驗證](#v0110-y07-gdn)。形狀、分組、嵌入查表和有效 γ 要精確相同，其餘值須有限且逐元素滿足 `abs(x−ref) ≤ 1e−5 + 1e−5 × abs(ref)`。

每站另測全零、全一、F08 非均勻向量、縮小至 1/1024 的偏移 F08、Rust 合成表的 ID 42 嵌入；後三列使用交替原始權重 `−0.5, 0.25`。這不是第二個完整模型。錯列對照以 43 取代查詢序列中的 42，首差在零起算第 1 列；34 站各於合成第 3 列漏加 epsilon，首差均在該列。先驗錯列確實是 ID 43、數值確實符合無 epsilon 算式，任意改壞一個值不算通過。

### 本機結果與重跑

2026-12-22，固定 Tiny Qwen4，Windows 10 x64 19045、雙 Xeon E5-2697 v4、Rust 1.99.1、MSVC linker 14.44.35229.0、SDK 10.0.26100.0。上游用 `ref312` 單執行緒 CPU。`release --no-default-features` 正式 CLI 的 SHA-256 是 `9bb2de014362dcf89988b6e0d6f2d8ead51a6244e1be7b3a4c17507f67204f31`，含探針的測試執行檔是 `336835666eb6038d72a823aa5cabafe8a40af47a24d0df4c399c884707393562`。證據在 `%LOCALAPPDATA%/LayerFerry/v0111-norm-01/`，摘要見[開發紀錄](../MEMORY.md)。

- 原始表與合成表各查三筆，四路輸出均與各自的參考完全相同。34 站共 450 次呼叫、690 組、22,272 個輸出元素；單站和串接驗同一批資料，各 450/450，不重複加總。單站最大絕對差 `9.54e−7`，串接輸入 `2.61e−8`、輸出 `1.79e−6`。另驗 170 個合成向量，輸出和有效 γ 最大絕對差均為 0；35 個故障對照均定位成功。
- Rust 88 項、Python 74 項通過。FP32 原生仍為 48/50（長度 2,052、2,053），Y11 測試圖原生仍為 256/261（兩個前綴及強制步 4,132、4,191、4,220）。穩定組分別為 50/50、261/261。兩份 FP32、Y11、GDN 和 QSA 報告與 v0.1.10 相比，只有執行檔識別不同。原生失敗仍保留，不以穩定組替代。

用已準備固定三檔、專案本機 Cargo 啟用腳本和隔離 Python 的 PowerShell，從專案根目錄執行：

```powershell
. ./.local/activate.ps1
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
$job = Join-Path $env:LOCALAPPDATA ('LayerFerry/norm-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
$env:HF_HUB_OFFLINE = '1'
& $py -I tests/reference/test_norm.py
if ($LASTEXITCODE) { throw 'Python norm tests failed' }
$log = & $py -I tests/reference/norm_ref.py --out "$job/reference"
if ($LASTEXITCODE) { throw 'Norm reference failed' }
$proof = @($log)[-1].Trim()
if ($proof -cnotmatch '^[a-f0-9]{64}$') { throw 'Missing norm digest' }
Write-Output "Norm reference SHA-256: $proof"
cargo test --release --frozen --no-default-features --lib y07_norm -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust norm tests failed' }
& $py -I tests/reference/check_norm.py --reference "$job/reference" --sha256 $proof --out "$job/candidate"
if ($LASTEXITCODE) { throw 'Check norm candidate and first difference' }
```

單獨執行上面的 Cargo 測試不會載入外部參考。最後一步才會核對單站和串接，應回 `PASS 34 35` 和報告摘要。另起新目錄重跑，`reference/reference.json`、`reference/stations.json`、`candidate/candidate.json`、`candidate/report.json` 均與首輪逐位元相同。這是 Y07 的 CPU 子集，不代表 T02 全數通過。

## v0.1.10 Y07 GDN

### 防止壞狀態進入下一列

- [GDN 入口](../src/qwen4/gdn.rs)在每列使用快取前檢查 3×512 卷積歷史、8×32×32 循環矩陣及有限值。這與 `commit_span` 首尾檢查不同：若在私有分段內少一個元素，不能讓切片略過殘段，也不能等到卷積內部斷言才發現。錯誤帶零起算位置、層和站名。
- 每個 V 頭按 `floor(h/2)` 取 Q/K，載入時計算一次 `a = −exp(A_log)`。[CPU 核心](../src/cpu/gdn.rs)檢查 a 有限且嚴格小於零、`u = α + dt_bias` 有限、`d = exp(a × softplus(u))` 在 [0,1]。FP32 的 `softplus` 在 `u>20` 時直接回傳 u，否則用 `log1p(exp(u))`。d 下溢成 0 允許，測試另記次數。零鍵、首格為 1、零偏置和零 A_log 的四步結果是 1/16。Python 另用 Tiny 第 0 層的真實參數驗 α=0 時 d 約 0.26894142。
- 有限的大數仍可能使平方和溢位；若只看最後輸出，取倒數後會誤得全零。現在正規化前檢查 Q/K 平方和與讀出向量能量，也檢查投影、卷積、閘門和更新後的矩陣。測例使用人工極端值，沒有證據顯示固定模型在一般輸入會自然發生此錯誤。
- [完整圖回滾](../src/runtime/executor/diagnostics/gdn.rs)先提交前三列，再分別在每個 GDN 層的私有副本注入記憶體截短、少一列卷積、尾列 NaN、矩陣 Inf。四種錯誤都在第 4 列對應層拒絕。另在完成運算後、正式提交前取消，確認舊狀態未變；重送後比對從空狀態處理四列的結果，包括游標、GDN、QSA、PLE 卷積和下一次查表。此處不驗磁碟快照、硬體故障，也不保證能在一般推論偵測任意有限值竄改。

### 獨立參考和候選範圍

[參考產生器](../tests/reference/gdn_ref.py)在啟動 Rust 候選前使用固定 Tiny 三檔、單執行緒 FP32 eager、無快取，取得第 0、1、2、4、5、6 層注意力的輸入和輸出。輸入 ID 為第 01 章 `id[t]=(17×t+42) mod 8192` 的前 39 列；另一組按 F08 用 `f(j) = (((37j + 11) mod 127) − 63) / 64` 依序填入 `[39,8]`。NumPy 分別從空歷史重建卷積、每頭遞迴、門控和輸出，原始組再核對上游的每一列輸出。前 10 列以另一種 FP64 逐頭算式核卷積、原始尾列、矩陣、門控結果及輸出。合成組不冒充上游整圖。

[比對器](../tests/reference/check_gdn.py)先驗外部摘要、檔名、環境、模型與參考來源，重建 FP32 資料後才啟動[測試探針](../src/qwen4/gdn/probe.rs)。連續值逐元素要求 `abs(x−ref) ≤ 1e−5 + 1e−5×abs(ref)`；輸入和離散的頭配對編號精確核對。`reference.json` 的 `names` 順序和 `shapes` 定義每列連續小端 FP32 欄位；`report.json` 按輸入、層和模式保留最大絕對差、非零參考最大相對差、超限數、首差座標、切法與實際輸入摘要。參考和候選均保留逐列 `.f32`，禁止用候選反填。

- `isolated` 每列重設為參考的上一步原始尾列與矩陣。記下當站的 Rust 答案，再注入凍結的運算元給下一站。一次遞迴讀取、差分和外積更新是同一站。刻意改變第 4 列的投影、正規化及門控三個輸入，只准該列直接用到它們的 `features`、`tail`、`gated`、`output` 變動。
- `chain` 與 `split` 都只接收 39×8 輸入。前者整段，後者依 `3+1+4+1+30` 交接單層的私有狀態。各自對照參考，再要求兩者所有列及欄位位元一致。這是逐層驗證，完整 `Sequence` 交易另測。
- 六層各自反轉卷積時間順序、或在第 3 列交接後清掉最新原始尾列，首差必須落在 `features` 的零起算位置 0、3。這兩項都在獨立測試程序中改動 Rust 計算或歷史，不是只改比較結果。

### GDN 實測與回歸

2026-12-22，固定 Tiny Qwen4，Windows 10 x64 19045，雙 Xeon E5-2697 v4，Rust 1.99.1，MSVC linker 14.44.35229.0，SDK 10.0.26100.0。上游使用 `ref312` 單執行緒 CPU。以下兩個執行檔都是 `release --no-default-features`，SHA-256 分別為正式 CLI `5a6b45a02d20da3dff3d14c3e6b5f9c042c69a3ad1b5ffc6ca6b235ca6bb20f7`、含探針的測試執行檔 `4bde1848d146260718e3a6c587bc9e2e8e669a976bf287ab2e505db77fba0561`。原始證據位於 `%LOCALAPPDATA%/LayerFerry/v0110-gdn-01/`，以 `verified/summary.json` 及[開發紀錄](../MEMORY.md)的摘要為準。

- 兩種輸入 × 六層 × 39 列，共 **468 個觀察點**。三種模式各 468/468，沒有把相同觀察點加總成三倍。單站所有欄位最大絕對差 `1.19209e-7`，整段和分段 `1.78814e-7`；後兩者的輸出最大差 `4.65661e-9`，循環矩陣最大差 `4.65661e-10`。兩種切法的 22 個欄位逐位元相同。沒有觀察到衰減下溢。
- 參考內部核對：FP64 小算式最大差 `1.58553e-8`，原始組對上游輸出最大差 `2.79397e-9`。六層各有兩個故障首差和一個隔離檢查，共 18 項，均符合預期。另開目錄依下方指令重跑，參考清單及候選報告的 SHA-256 均相同。
- Rust **84** 項通過（函式庫 53、離線 4、文件 1、固定模型 4、診斷 22），Python **62** 項通過。診斷用兩種建置執行，只計一次。QSA 仍通過 8,212 列遮罩檢查；Y03 兩組短例各 156 次、長穩定組 278 次觀察通過，Z06 長穩定組 139 次通過。Y03 沿用先前核過來源的上游資格；長原生組資格失敗，未作 Rust 對照。
- 整圖比較另計。正式 FP32 穩定組 **50/50**，原生 **48/50**，差 `length-2052-0.npz` 和 `length-2053-0.npz`。Y11 測試圖僅將 routed down 存為 Q8_0 再解碼運算，穩定組 **261/261**，原生 **256/261**，差 `prefix-2052`、`prefix-2053`、`force-4132`、`force-4191`、`force-4220`。兩個含原生差異的比較均回傳 1，失敗清單與 v0.1.9 相同。這是 [Y07](design/08-verification.md#y07-逐算子放行) 短例的 GDN CPU 子集，不代表其餘算子、長序列狀態、CUDA 或正式 GGUF 已通過。

### 重跑 GDN

在專案根目錄開啟 PowerShell，沿用[獨立數值對照](#獨立數值對照)的外部環境。每次建立新目錄，不覆寫舊證據。

```powershell
. ./.local/activate.ps1
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry/ref312/Scripts/python.exe'
$job = Join-Path $env:LOCALAPPDATA ('LayerFerry/gdn-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
$env:HF_HUB_OFFLINE = '1'
& $py -I tests/reference/test_gdn.py
if ($LASTEXITCODE) { throw 'Python GDN tests failed' }
$log = & $py -I tests/reference/gdn_ref.py --out "$job/reference"
if ($LASTEXITCODE) { throw 'GDN reference failed' }
$proof = @($log)[-1].Trim()
if ($proof -cnotmatch '^[a-f0-9]{64}$') { throw 'Missing GDN digest' }
Write-Output "GDN reference SHA-256: $proof"
cargo test --release --frozen --no-default-features --lib y07_gdn -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust GDN tests failed' }
& $py -I tests/reference/check_gdn.py --reference "$job/reference" --sha256 $proof --out "$job/candidate"
if ($LASTEXITCODE) { throw 'Check GDN candidate and first difference' }
```

## v0.1.9 Y07 RoPE 與 QSA

### 可見範圍與快取保護

`M` 是已處理列數，當前列位置為 `M−1`。選擇器只用前 `M // 4` 個完整組，另保留 `M % 4` 筆尾列。測試曾用 640 組的儲存空間查前 3 列，舊版錯選 2,048 列；修正後只取 0、1、2。這是擴大底層緩衝區時的反例，並非已觀察到正式 CLI 逐列推論讀取未來資料。

- [CPU 選區](../src/cpu/qsa.rs)先檢查非空前綴、查詢寬度和可用組數；有多餘組也不讀。可見組超過 512 時按分數降序，同分時較小組號優先。ReLU 前拒絕非有限點積，不讓 `max(0)` 掩蓋 NaN。M=2,051／2,052／2,053 分別可見 2,051／2,048／2,049 列。另驗同分、最後一組只高一個 FP32 刻度、最舊組最高分及遮罩後的污染值。
- [QSA](../src/qwen4/qsa.rs) 在每次使用尾鍵前核對 [KV 結構與絕對位置](../src/context/index.rs)。舊版在驗票後、湊滿第四列之前被改動位置，可能因尾鍵被取走而漏檢。索引投影及新壓縮鍵現在即使尚未超過 512 組，也不能帶著非有限值進入快取。只查當下資料與有界結構，不掃描全部歷史。
- [實際回滾測試](../src/runtime/executor/diagnostics/qsa.rs)在第 3、7 層分別插入錯位尾鍵和 NaN。3+1 的錯位在位置 3 被拒；6+3 在位置 7 形成非有限壓縮鍵時退回第 6 列的狀態，提交前取消也退回同一處。重試至 9 列與整段一致，只留位置 8 的原始尾鍵。這不表示可以偵測任意有限值竄改，也不是外部快照匯入。

### 單站與串接怎麼分

[獨立參考](../tests/reference/qsa_ref.py)先從固定三檔載入上游 CPU FP32 eager，取 `id[t]=(17×t+42) mod 8192` 的 2,053 列無快取輸入，以上游穩定選擇器擷取第 3、7 層注意力輸入、輸出和選列。另一組以 F08 的 `((37×i+11) mod 127−63)/64` 依序填 `[2053,8]`。兩組均由 NumPy 從原始權重獨立重建各站，不讀 Rust 結果。`tiny-y07-qsa-v2` 另存整段 K/V、原始索引鍵及完整壓縮組。前 10 個前綴另以複數旋轉與逐頭 FP64 小算式核對，合計 320 次陣列檢查。原始組另逐列核對上游兩層選區，共 4,106 次。

[比較器](../tests/reference/check_qsa.py)先驗參考摘要、檔案、來源、測例與形狀，再重建並核對封存值。每個輸入、每層各啟動兩次獨立的 Rust 測試程序：

1. [單站注入](../src/qwen4/qsa/probe/isolated.rs)：各算子分別接收凍結的參考運算元。例如選列接收固定分數、注意力接收固定 Q/K/V 與列號、輸出投影接收固定閘門乘積。用刻意不相容的中間輸入測試，確保不會偷用前站候選結果。
2. [串接](../src/qwen4/qsa/probe.rs)：只注入每列的 8 維輸入。Rust 從空快取跑完該層，每列驗索引有序、唯一且因果，所有有效列的可見位元組依序累積成摘要。未達裁切門檻時，正式推論不計算分數；測試在觀察點額外核對打分，不以它改變選區。

兩路觀察相同的 23 個前綴長度：1–10、255–257、511–513、2,047–2,053。每點比 23 個欄位，包含原始投影、逐頭正規化、旋轉、四鍵平均、組首位置、尾鍵、分數、選列、機率、兩個 KV 頭對應的 16 個查詢頭、閘門與輸出。各站保留陣列、最大絕對差、非零參考的最大相對差、超限數及首差座標。允差仍為 `1e-5 + 1e-5 × abs(ref)`。整數、可見範圍須完全一致。RoPE 只轉前 16 維，配對 `(i,i+8)`；其餘維度與該次旋轉前的輸入按位元比較。位置 0、1、255、256 及人工異軸 `(1,2,3)` 另驗軸序 `0,1,2,0,1,2,0,1`。人工異軸只驗算子，不代表多媒體推論。

### 本輪實測與限制

2026-12-22，固定 Tiny Qwen4、Windows 10 x64 19045、兩顆 Xeon E5-2697 v4、Rust 1.99.1、MSVC linker 14.44.35229、SDK 10.0.26100.0，CPU release。上游單執行緒，使用上節版本的 `ref312`。CLI SHA-256 `3fc18c7d283c2f37fe48bc07f5d8753eb78723c48ddac5c223280fcec0e15c18`；無預設功能的測試執行檔 `a152689e59940a42975e894a2372b1d0a6a247aecba099cab5753c92156b68b1`。

- 原始／公式 × 兩層 × 23 點，單站與串接各 **92/92**，不是 184 個不同前綴。單站最大差 `2.38419e-7`，串接 `9.53674e-7`，串接末端輸出 `7.45058e-9`。四條序列各 2,053 列的遮罩摘要一致，合計 8,212 列。另在參考副本驗 10 種錯誤：交換軸、交換 cos/sin、位置重設、用組尾旋轉、預旋尾鍵、重複尾位置、未來列、閘門切錯、KV 頭對調、注意力歸零。這些是檢查器負例，與實際回滾分開計。
- 上游輸入這一組，M=2,052 和 2,053 在兩層的第 512、513 名分差皆為零。穩定規則能重現相同選區；不把結果當作原生 `topk` 通過。正式 CLI FP32 穩定 50/50，原生 48/50，仍差 `length-2052-0.npz`、`length-2053-0.npz`。Y11 測試圖穩定 261/261，原生 256/261，仍差前綴 2,052／2,053 及強制重放 4,132／4,191／4,220。兩份有原生差異的比較均回傳非零。
- Y03 重新使用已驗摘要的上游資格，兩個短組各 156 次、長穩定組 278 次觀察通過。長原生資格仍被拒，未跑該組 Rust 候選。Z06 長穩定組 4 探針與 135 主票通過。Rust 共 79 項（50 函式庫、4 離線、1 文件、4 模型、20 診斷），Python 51 項。這是 [Y07](design/08-verification.md#y07-逐算子放行) 的 CPU 子集，不是 T02 整體放行、CUDA 或正式 GGUF 測試。

### 重跑 Y07

從專案根目錄進入已啟用 Rust、MSVC 的 PowerShell，`$py` 沿用上節的隔離環境。以下示範本機路徑。每次新開外部目錄；重建參考後，只用當次產生器印出的摘要。修改 `qsa_ref.py`、`check_state.py`、`generate.py` 或 `retention.py` 都需重建。候選程式不覆蓋參考或上次報告。

```powershell
. ./.local/activate.ps1
$root = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $root 'ref312\Scripts\python.exe'
$job = Join-Path $root ('y07-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --lib y07_ -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust Y07 failed' }
& $py -I tests/reference/test_qsa.py -v
if ($LASTEXITCODE) { throw 'Python Y07 failed' }
$log = & $py -I tests/reference/qsa_ref.py --out "$job\reference"
if ($LASTEXITCODE) { throw 'Reference failed' }
$proof = $log[-1].Trim()
if ($proof -notmatch '^[0-9a-f]{64}$' -or (Get-FileHash "$job\reference\reference.json").Hash -ne $proof) { throw 'Invalid reference digest' }
& $py -I tests/reference/check_qsa.py --reference "$job\reference" --sha256 $proof --out "$job\candidate"
if ($LASTEXITCODE) { throw 'Check Y07 candidate and first mismatch' }
Get-FileHash "$job\candidate\report.json"
```

完整回歸另依上節分跑原生及穩定組，凍結同一份 CLI。不要把上面的測試執行檔當成正式 CLI。

## v0.1.8 Y03 分段與冷重算

**為什麼要從原來的分段取列？** 截到第 2,052 列再跑，跟一次處理到 2,560 列、只看裡面第 2,052 列，理論上對同一段歷史做預測。但上游原生 QSA 在這兩種情況選了不同的列。只看分段最後一列或最高分 ID，會錯過這個差異。

### 正式執行器的變更

[執行器](../src/runtime/executor.rs)另計排程游標，每次把起點和實際列數交給 [Sequence::commit_span](../src/context/sequence.rs)。開始前及提交前都驗游標、六層 GDN 的卷積和矩陣長度、兩層 QSA 的 K、V、四列組數和未成組尾列位置。拒絕空票、超過 512 列、範圍溢位、舊游標與不完整狀態。失敗仍保留上一個完整分段。這是固定範圍的結構檢查，**不**在正式推論逐值比對歷史，也不禁止正常文字中的重複 token。Z06 從空狀態重建長探針時，改用不超過 512 列的私有分段；直到末列確認才發布探針結果。

### 參考與候選分開判定

- [A 和 B 的觀察點](../tests/reference/y03_oracle.py)只在測試使用。A 每次從零給完整前綴、`use_cache=False`、不傳舊狀態。透過鉤子讀取卷積前輸入、注意力 K/V、索引原鍵和完成組；要求原 GDN 分塊算子交出本來會丟掉的末矩陣，記錄後仍回傳空狀態。固定序列不含分隔 ID，PLE 歷史按輸入重建。B 只送新增 ID，驗快取物件連續、位置為絕對列、遮罩含整段歷史。兩者均為固定三檔、同一版上游 CPU FP32 eager；兩條路徑共用算子，不能取代 Y07。
- [上游自驗](../tests/reference/qualify_y03.py)先驗 `logical-v1` B 包、模型、程式及環境。短例 39 個前綴各從零重算兩次，核完全相同的摘要。長例固定重放 4,096＋128，M 為已處理的 token 數。在 M=256、257、2,051、2,052、4,096、4,223 從零重算 A。B 主序列仍為 135 票，從原票直接選出觀察列（票內零起算 255、256、2、3、511、0），逐列核 61 個欄位，包含完整 248,320 個 logits。票中間的四列不冒充已提交狀態。另從空快取重開 B，在四個中間位置也結票，共 139 票，六個指定點都與 A 核對九個邏輯狀態欄。重建舊 B 時每個主邊界都要核完整狀態摘要。上游出錯保留失敗報告，不准用這個 B 包評定 Y03 候選。
- [Rust 測試圖](../src/runtime/executor/diagnostics/retention/y03.rs)及[檢查器](../tests/reference/check_y03.py)核實資格摘要、測例、負例與檔案，再以同樣的分段跑 Rust。收到單列確認不代表整票已提交。每票另核開始、結尾、提交結果、實際游標；同一前綴換切法，Rust 的全狀態與觀察結果要逐位相同。浮點跨實作沿用前節容差，專家次序和有效選列精確比對。每筆 Rust 觀察事件上限 2,048 bytes，保留去重樣本，首差另存當前與最多兩個先前觀察點。這裡只重放固定 ID，不做額外取樣。

### 2026-12-21 驗證結果

Windows 10 19045 x64，兩顆 Xeon E5-2697 v4，固定 Tiny、Rust 1.99.1 release、Python 3.12.10 上游參考（PyTorch CPU 單執行緒）。正式 CLI SHA-256 `e3b1cbc7add974773bc09b1fc40ff950068c1fc827795efc7ef70906f6e9f354`，串流測試程式 `53c90dbee64f289f417d5555d6df808ba7b7a8990bbb53361dcf3d40afc5817b`。

- 短例原生和穩定兩組皆通過。每組 C=1、4、8、32 分別提交 39、15、11、8 票，每種皆觀察 39 列，即每組 156 次核對、73 次提交，只有 39 個不同前綴。
- 長例 `stable-index-v1` 上游 284 筆核對（4 封存探針、135 主序列重建、6 筆原票取列、139 另切）。Rust 主序列及另切各觀察相同的 139 個位置；合計 278/278，274 次提交，兩者均處理到 4,223。對 B 最大 logits 差 `5.9605e-8`，最大狀態差 `2.8611e-6` 以內；六處對 A 最大 logits 差 `3.7253e-8`。不代表重算全部 4,223 個前綴。Rust 長穩定組含報告共 37,622,356 bytes（0.035039 GiB），不含上游參考、資格檔與執行期記憶體。Z06 另以恰足預算重跑穩定 139/139。
- 原生上游 A 與 B 在原票 `[2048,2560)` 內 M=2,052 的第 7 層 `selected_rows` 首差。兩者 argmax 同為 73702，仍不合格。[遮罩寬度對照](../tests/reference/check_y03_width.py)先逐欄重現兩筆觀察。在 A 的 513 個有效分數中有 64 組零分；固定有效分數，只補 127 個 `-inf`，原生 top-k 排除的組從 113 變 346。反過來只去掉 B 的遮罩欄則從 346 變 113。穩定排序四種都排除 510。A 與 B 的有效分數本身最大差 `1.1921e-6`；上述對照各自固定一組分數，只改遮罩寬度，不能解釋所有原生差異。此項是上游內部自驗，不是上一版 Rust 對原生 B 第 3 層的差異。
- 故障控制：上游過 M=3 後單獨清空第 0 層 GDN、重送上一個 ID、把位置歸零，均在 M=4 被攔下，首差分別為第 0 層注意力輸出、輸入、第 3 層注意力輸出。Rust 測試票內 M=257 拒絕後游標仍為 0，重試與另切一致；C=8、M=11 改 logit 17 時保留 M=8。另一次只在檢查器收到 M=2,052 的資料後改動舊 K 的 `[0,255,19]`，報 `qsa_keys[32659]`，Rust 游標仍為 2,048。這是測試版握手回滾，不是正式 CLI 自動偵測浮點記憶體毀損。
- Rust 69 項、Python 35 項測試通過（含預期拒絕的負例）。另計正式 CLI 穩定 50/50、原生 48/50；Y11 混合長例穩定 261/261、原生 256/261。兩套逐列結果與 v0.1.7 相同，不把原生差異算成成功。仍未核發 T02 或實作 GPU 執行。

### 重跑 Y03

在專案根目錄 PowerShell 執行。先依[重跑 Z06](#重跑-z06)建立四個外部參考包，保留原始雜湊。每次新建資格目錄與候選目錄。此版最後會明確報原生長例未通過，不影響其他組獨立執行。

```powershell
# 沿用下節「重跑 Z06」產生四份 B 包後的 $run、$py、$names、$hashes。
. ./.local/activate.ps1
if (!$run -or !$hashes -or $names.Count -ne 4) { throw 'Prepare all four Z06 references first' }
$job = Join-Path $env:LOCALAPPDATA ('LayerFerry/y03-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --lib y03_ -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust Y03' }
& $py -I tests/reference/test_y03.py
if ($LASTEXITCODE) { throw 'Y03 observations' }
& $py -I tests/reference/test_y03_plan.py
if ($LASTEXITCODE) { throw 'Y03 coverage' }
$rejected = @()
$errorsFound = @()
foreach ($name in $names) {
    $b = "$run/b-$name"
    $q = "$job/qual-$name"
    $env:HF_HOME = "$job/hf-$name"
    $text = & $py -I tests/reference/qualify_y03.py --reference $b --sha256 $hashes[$name] --out $q
    $rc = $LASTEXITCODE
    $text
    $sha = (($text | Select-Object -Last 1) -split '\s+')[-1]
    if (!(Test-Path "$q/qualification.json") -or $sha -ne (Get-FileHash "$q/qualification.json").Hash) {
        throw "No complete qualification for $name"
    }
    if ($rc) {
        $rejected += $name
        if ($name -eq 'native') {
            & $py -I tests/reference/check_y03_width.py --qualification $q --sha256 $sha --out "$job/mask"
            if ($LASTEXITCODE) { $errorsFound += 'width control' }
        }
        continue
    }
    & $py -I tests/reference/check_y03.py --reference $b --qualification $q --sha256 $sha --out "$job/rust-$name"
    if ($LASTEXITCODE) { $errorsFound += "Rust $name" }
}
if ($rejected -contains 'native' -and $rejected -notcontains 'short') {
    & $py -I tests/reference/test_y03_run.py "$run/b-short" "$job/qual-short" "$job/qual-native"
    if ($LASTEXITCODE) { $errorsFound += 'Y03 gate or rollback' }
}
if ($errorsFound.Count) { throw "Check failed: $errorsFound. Rejected: $rejected. See $job" }
if ($rejected.Count) { throw "Not qualified: $rejected. See $job" }
```

## v0.1.7 Z06 串流核對與留存

**這輪抓到的錯誤。** 固定 Tiny、FP32、C=512，第五段結束（M=2,560）時，Rust 和獨立上游 B 的末列預測都是 107313。核對歷史才發現第 3 層 QSA 的第 2,188 個 token（零起算 position 2187）有不同的 K、V。回到該列，第 2 層路由第八、九名是 14、12 號，參考機率的 FP32 位元分別為 `1023542959`、`1023542958`。舊版即使輸入上游原始 gate logits，也會因 32 項依序加總而捨入成同分，選了 12 號。

[路由分母](../src/cpu/moe.rs)改成八路 FP32 累加，每路依次加 ID `i, i+8, i+16, i+24` 的平移指數，再依 4、2、1 的跨度合併。仍取一次 FP32 倒數後逐項相乘，同分才取較小 ID，八個入選機率再除以同一總和。這個修改也用於正式 CPU 路徑；沒有更動 QSA 的排序、除法或容差。`route_preserves_top_eight_boundary` 保存上游 logits 位元而非候選答案。修正後重跑正式 CLI `--trace` 到 M=2,188，該列八層專家次序皆與 B 一致，第 2 層 MLP 輸出最大絕對差由 `2.4724e-5` 降至 `1.6371e-11`。

### 比對哪些資料

- [獨立參考](../tests/reference/retention_ref.py)先從固定三檔，以 CPU FP32 eager、單執行緒建立 B 包，`logical-v1` 每點包含 61 個觀察欄位（含末列全詞表）與 9 個狀態欄位。短例 39 個前綴各存一份。長例固定重放 4,096＋128，主序列前八段各 512 列、後續逐列到 M=4,223，共 135 票。另從空狀態產生 M=256、257、2,051、2,052 四個探針，不改主序列；最後一個續段 ID 不再送回模型。此處不是自由生成，也不是對每個提示位置投影全詞表。
- 每點驗六層 GDN 的遞迴矩陣及最近三列卷積輸入、PLE 兩個歷史 ID 和九列卷積、兩層 QSA 的**所有有效** KV、完整四列組的壓縮鍵、未滿四列的原始鍵和位置。對齊邏輯排列，歷史 ID 由新到舊，卷積由舊到新。上游未成組的候選均值不算完整組，尾鍵只取有效列；無填充單序列的尾位置由 M 推導，不宣稱上游另存位置欄。連續值仍驗 `abs(x-ref) <= 1e-5 + 1e-5*abs(ref)`；離散值逐項核對，非有限值拒絕。
- 主序列 KV 和完整組只存新增列。每個分段另有**完整邏輯狀態**的 SHA-256，生成時先從前段還原核對；候選執行時重驗清單、分段及重建後摘要，再比數值。跨實作不要求浮點位元相等。`stable-index-v1` 只切換上游 QSA 穩定選列；MoE 仍用上游原始 gate。原生組獨立留存，不用穩定結果覆蓋。
- [Rust 測試執行器](../src/runtime/executor/diagnostics/retention.rs)在 `Sequence::commit` 內送出待提交狀態。[檢查器](../tests/reference/check_retention.py)先記錄比對、摘要與所需樣本，回覆該票編號後才可提交。短例再由空狀態分別重算同樣的 39 個前綴；摘要相同只存事件。長例成功留上述四探針和 M=4,096、4,223 共六對。發現差異即停，主序列最多另存失敗票與前兩個已處理邊界。探針互相獨立，不把前一探針當主序列已提交的位置。

### 預算和失敗處理

[預算](../src/planner/evidence.rs)與[寫入器](../tests/reference/retention.py)各自計算後核對。按 [Z06](design/03-placement.md#z06-即時比對與留存預算) 的整頁反例，主序列每票存兩份完整頁就要 2,696,251,248 bytes（2.511 GiB），未含 logits。六個指定點加三個首差保留位置的狀態和 logits 估算為 202,662,288 bytes。這兩個數字都**不是**實際檔案大小。

- 長例單檔編碼上限 11,521,160 bytes；18 份樣本檔、1 份暫存額度、139 個各至多 4,096 bytes 的事件和 262,144 bytes 終態，共 219,733,528 bytes（0.20464 GiB）。比對工作區按 14 份單檔加 33,554,432 bytes 暫存計 194,850,672 bytes（0.18147 GiB）。只計候選比對資料預算，不是配置器、模型、整個行程 RAM 峰值或 Python 上游 A 的記憶體保證。
- 新目錄獨占、暫存寫完同步並核摘要、同目錄硬連結不覆寫，最後重驗清單中的檔案才發布 `report.json`。本機須支援硬連結。報告缺失不是成功。工作區少 1 byte 回 `BUDGET/POOL_LIMIT`；配額或可用空間不足回 `EVIDENCE/INCOMPLETE`。測試注入 ENOSPC、短寫、半途拋錯、參考毀損、樣本被換及位置不符，不會刻意塞滿實體磁碟。故障注入在 M=4,100 改第 17 號 logit，主序列保持 M=4,099；保留 4,098、4,099、4,100，不提交出錯票。不是斷電測試，也不改正式驗檔命令的輸出上限。

### 重跑 Z06

依上節準備工具鏈、模型和隔離環境。以下在專案根目錄的 PowerShell 執行。先產生四個獨立參考包並保留生成器印出的摘要，再啟動候選。每個 `--out` 都是新的外部絕對路徑。改參考程式（包括格式化）後要重建參考，不得更新舊清單掩蓋差異。

```powershell
. ./.local/activate.ps1
$root = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $root 'ref312/Scripts/python.exe'
$run = Join-Path $root ('z06-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --lib z06_ -- --include-ignored
if ($LASTEXITCODE) { throw 'Rust Z06' }
& $py -I tests/reference/test_retention.py
if ($LASTEXITCODE) { throw 'Z06 writer' }
& $py -I tests/reference/test_retention_state.py
if ($LASTEXITCODE) { throw 'Z06 cache' }
$hashes = @{}
$names = 'short-native','short','native','stable'
foreach ($name in $names) {
    $env:HF_HOME = "$run/hf-$name"
    $case = if ($name.StartsWith('short')) { 'short' } else { 'long' }
    $flags = @()
    if (!$name.EndsWith('native')) { $flags += '--stable-index' }
    $line = & $py -I tests/reference/retention_ref.py --case $case --out "$run/b-$name" @flags
    if ($LASTEXITCODE) { throw "B $name" }
    $hashes[$name] = ($line -split '\s+')[-1]
    if ($hashes[$name] -ne (Get-FileHash "$run/b-$name/reference.json" -Algorithm SHA256).Hash) { throw 'B hash' }
    Write-Output $line
}
& $py -I tests/reference/test_retention_run.py "$run/b-short" "$run/b-stable"
if ($LASTEXITCODE) { throw 'Z06 faults' }
foreach ($name in $names) {
    & $py -I tests/reference/check_retention.py --reference "$run/b-$name" --sha256 $hashes[$name] --out "$run/after-$name"
    Write-Output "$name exit=$LASTEXITCODE"
}
```

**2026-12-21 實測。** Windows 10 19045 x64，兩顆 Xeon E5-2697 v4，Rust 1.99.1 release、`--no-default-features`，固定 Tiny 與本頁的隔離 Python。Z06 無預設功能測試程式 `66f3e8dd024b7f78c0b1c3722a87613307e2954734ecc707fdce167aa4642b7b`；正式 CLI `bf8e67320286670c18bf89218e07cf806e95ed77cc30a099a6189fcd5c718330`。

- 兩個短組各 78 次核對、39 對存檔。長例用恰足預算，穩定組 139/139，最大狀態差 `2.8610e-6`、logits 差 `5.9605e-8`。候選含報告 74,986,339 bytes（0.06984 GiB）；獨立 B 包另計 196,488,179 bytes（0.18299 GiB）。以上為檔案長度，不是磁碟配置單位或 RAM。
- 原生長例在第四個獨立探針 M=2,052、第 3 層 `selected_rows` 首差即停止（exit 1），前 3 個探針通過，主序列未啟動；不能寫成原生跑完 139 點。另一套正式 CLI 比對穩定 50/50、原生 48/50；Y11 混合長例穩定 261/261、原生 256/261。失敗位置不變，未放寬容差。
- Rust 共 63 項通過。Z06 的 Python 測試 8＋2＋5 項通過。此項不替代 Y03 的其他切票、原票內抽列與 A 冷重算、Y07 其餘故障、跨程序中斷重建、T09 放行、CUDA 或正式雙片模型驗收。

## v0.1.6 Z05 CPU 雙端派送

**範圍。** [Z05](design/04-experts.md#z05-混合派送的分母反例) 在 Rust 測試程式中以主執行緒和一個有工作才建立的 CPU 執行緒模擬兩端。兩端共用同一模型，沒有複製整份權重、使用 CUDA、跨裝置搬移或實測匯流排。正式 `tiny infer` 繼續用單端 FP32。測試另用 Y11 的八層 routed down Q8_0 布局，乘加仍用 FP32。

**執行規則。** [路由](../src/cpu/moe.rs) 先決定八個專家，以全體入選機率和正規化一次。[派送](../src/experts/dispatch.rs) 以 32、24、16 為本地專家 ID 上界（不含），其餘交給另一端；這是每層 32 位專家的歸屬，不是每列的命中比例。按專家分組時保留原列、槽、權重和票號。遠端每一列只取一份輸入，每槽傳回未加權 down 向量。[合併](../src/experts/merge.rs) 驗模型實例、票號、造訪、層、列、槽、歸屬與權重位元。八槽和共享結果皆唯一、完整且有限，才按原槽序加權，再加一次共享分支；不依完成次序加總。

**重跑。** 在專案根目錄啟用本機 Cargo，先依本頁準備固定三檔與隔離環境。下列命令分別跑合成錯誤、含模型的兩項診斷、檢查器負例與獨立 NumPy 對照。每輪報告用全新外部絕對路徑，既有檔案會被拒絕。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = Join-Path $base 'ref312\Scripts\python.exe'
$run = Join-Path $base ("z05-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
cargo test --release --frozen --no-default-features --lib experts::tests
if ($LASTEXITCODE) { throw 'Z05 ticket contract failed' }
cargo test --release --frozen --no-default-features --lib z05_ -- --ignored
if ($LASTEXITCODE) { throw 'Z05 Tiny graph failed' }
& $py -I tests/reference/test_dispatch.py
if ($LASTEXITCODE) { throw 'Z05 negative controls failed' }
& $py -I tests/reference/check_dispatch.py --report "$run\dispatch.json"
if ($LASTEXITCODE) { throw 'Z05 NumPy comparison failed' }
```

**本機驗證（2026-12-21）。** Windows 10 x64、Xeon E5-2697 v4、Rust 1.99.1 release、固定隨機 Tiny、NumPy 2.5.3。下列數量皆按單輪計；三次 NumPy 報告相同。

- [合成測試](../src/experts/tests.rs)：相對質量和全 32 位 logits 兩種入口。7＋1、4＋4、1＋7 分法和全本地對照皆得 `13/3`（FP32 容差）。兩端各除自己的分母會得到 `12.2`、約 `9.307692`、`6`，在權重檢查拒絕。另驗全遠端、拆批逆序、逐槽遺失、重複回傳、錯票、非有限值與共享分支漏算或重算。
- [整圖自洽](../src/runtime/executor/diagnostics/dispatch.rs)：`z05_full_graph_and_rollback` 將派送結果接回八層逐列前向。兩種權重布局 × 三種歸屬 × 固定序列前 39 列共 234 列，逐列與同布局單端 Rust 比較殘差、序列狀態與 248,320 個 logits，共 58,106,880 個分數相等。六組都在位置 7 的層 7 漏一槽，核對整列回滾後換票重跑。未用這個結果代替上游模型對照。
- [算子重算](../tests/reference/check_dispatch.py)：`z05_real_experts` 擷取 39 列 × 8 層未改動的 MLP 輸入；第 0、4 層另跑固定向量，各一列原始路由與八列指定 ID。從原始 BF16 重建 FP32 及 Q8_0 解碼矩陣，重算路由、權重、各槽 down、共享閘門及合併值。Rust 另以相同輸入重算並輸出 router 分數及共享係數供核對。60 批共 1,980 列次、15,840 槽次；三種歸屬的合併結果相同。相對 NumPy 的最大絕對差：單槽 `1.74623e-10`、合併 `7.27596e-11`。這是給定 MLP 輸入的局部驗證，並非獨立生成 1,980 個 token。
- 排除指定探針後，每種布局各 312 列次、2,496 槽次。24 位本地時，另一端處理 626 槽、取 290 份輸入；16 位本地時為 1,322 槽、312 份輸入。每份輸入與每槽回傳各按 32 bytes 計，報告只列邏輯向量資料量，不含元資料與配置器。

**回歸界線。** 4,096＋128 長例仍走既有單端路徑。正式 FP32 穩定 50/50、原生 48/50；測試版 Y11 混合長例穩定 261/261、原生 256/261。原生差異位置與 v0.1.5 相同。這不是正式 T05、Z12 或 T09 證明，亦未完成 Z06 留存預算。

## v0.1.5 Y11 長序列與路由

沿用 v0.1.4 的 BF16 來源與 `tiny-down-q8-0-v1`。只有測試版把八層 routed down 存為 Q8_0，再以 FP32 計算。一般 `tiny infer` 仍是 FP32。兩條路徑共用的 [MoE 路由](../src/cpu/moe.rs) 改為按 ID 順序累加 32 個平移後的 FP32 指數，取一次 FP32 倒數後逐項相乘，**再**依機率降序、同分 ID 升序取前八。入選後第二次正規化仍逐項除以入選機率和。QSA 原有除法不變。

**重現。** 先依本頁準備固定三檔與隔離環境，從專案根目錄啟用本機 Cargo。每次建立全新外部目錄，先產生兩組參考再啟動候選。比較器發現任一模式不合會寫兩組結果並以非零碼結束，不能因此忽略原生差異。中斷或結構不完整時不產出完整報告。

```powershell
. ./.local/activate.ps1
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry\ref312\Scripts\python.exe'
$run = Join-Path $env:LOCALAPPDATA ("LayerFerry\y11-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
$env:HF_HOME = "$run\hf-cache"
& $py -I tests/reference/test_quant_long.py
if ($LASTEXITCODE) { throw 'invalid test contract' }
& $py -I tests/reference/quant_long.py --out "$run\q8-native"
if ($LASTEXITCODE) { throw 'native reference failed' }
& $py -I tests/reference/quant_long.py --out "$run\q8-stable" --stable-index
if ($LASTEXITCODE) { throw 'stable reference failed' }
& $py -I tests/reference/check_quant_long.py --native "$run\q8-native" --stable "$run\q8-stable" --out "$run\candidate"
$comparison = $LASTEXITCODE
& $py -I tests/reference/check_qsa_history.py --native "$run\q8-native" --stable "$run\q8-stable" --out "$run\history"
if ($LASTEXITCODE) { throw 'QSA history check failed' }
if ($comparison) { throw "Y11 differences or incomplete run: $run\candidate" }
```

**觀察位置。** [獨立參考](../tests/reference/quant_long.py) 先在上游 CPU 單執行緒 eager 模型換入 NumPy 從來源重建的矩陣。B 用有狀態分塊；A 從零抽驗長度 256、257、2,051、2,052、2,053，以及重放和自由生成各自的 4,096、4,223。重放用固定公式續段，原始 argmax 不作下一個輸入。自由生成只送回前 127 個輸出。每條長路徑以 C=512 執行 135 次 forward，處理 4,223 個位置。這不是逐一投影 4,096 個提示位置的全列測試。

[比較器](../tests/reference/check_quant_long.py) 在執行前驗證兩組清單、來源與分段摘要。由 [Rust 測試版](../src/runtime/executor/diagnostics/quant/long.rs) 或明列 `--workstation` 的[工作站固定長例](../src/runtime/executor/q8_long.rs) 另行量化，每次提交後觀察選取列。工作站使用獨立 `workstation_exe` 識別，不能與 `test_exe` 混用。每組 261 個檢查點（5 個前綴、128 次固定續段、128 次自由生成），每點核對全詞表及其餘 60 個陣列。選列只移除參考 padding、按位置比較，專家順序和 ID 必須精確。浮點保持原逐元素門檻 `1e-5 + 1e-5 × abs(ref)`，差異留首個座標和超限數。測試執行檔另記摘要，不用正式 CLI 的身分。候選逐筆串流，留抽查點及各模式首差。跨精度只在相同固定續段另比 Rust FP32，對照暫存檔結束即關閉。

**2026-12-21 實測。** Windows x64、Xeon E5-2697 v4、Rust 1.99.1 release、固定隨機 Tiny 三檔，無 GPU。穩定 QSA 選擇器 `stable-index-v1` 由 260/261 改善到 261/261，修正後最大 logits 絕對差 `6.14673e-8` 以內。原生 256/261，兩者自由生成的 128 步均通過。跨精度固定續段 1,024 組專家集合改變 0、128 次 argmax 改變 0，最大 logits 絕對差約 `1.01661e-4`，此數字不適用於同精度門檻。FP32 正式 CLI 另測 50 個檢查點，穩定 50/50、原生 48/50。

- 自由生成 M=4,151，第 1 層的專家 11 和 5 在上游參考中相差一個 FP32 間距。舊實作在全體正規化逐項除法時捨入成同分，選取順序反轉。`route_preserves_adjacent_probabilities` 以獨立參考該層輸入與 gate 權重計算的 logits 重現。未以重排答案或修改誤差門檻消除差異。
- 原生 M=2,052、2,053 首差在第 3 層 QSA 同分選列。固定續段 M=4,132、4,191、4,220 首差在第 7 層，當步分界並非同分。[歷史對照](../tests/reference/check_qsa_history.py) 僅將提示八塊第 3 層改為穩定選列，第 7 層及續段維持原生，128 個觀察點的選區和 logits 便與穩定組相同。這是另外的上游對照，不改寫原生失敗紀錄。

**界線。** 此為 Y11 CPU 長例，不代表完整 Y03 狀態驗收、Z06 全部預算負例、三次正式聯測、T09、GGUF 或 CUDA。先前各版下的數字為該版歷史紀錄。

## v0.1.4 Y11 混合精度測試

先依上節準備隔離 Python、專案 Rust 工具鏈和固定三檔。在已啟用 Cargo 的專案根目錄執行：

```powershell
cargo test --release --frozen --no-default-features --lib q8_0
cargo test --release --frozen --no-default-features --lib planner::kernels
cargo test --release --frozen --no-default-features --lib y11_mixed_graph -- --ignored
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry\ref312\Scripts\python.exe'
& $py -I tests/reference/quant.py
if ($LASTEXITCODE) { throw 'Y11 comparison failed' }
```

**路徑。** [混合 Tiny 圖](../src/runtime/q8_lab.rs) 僅供 `cfg(test)` 診斷及 `cuda` 建置的[固定工作站短例](cuda-lab.md#v028-dev17)使用，兩者均在 CPU 計算。從經驗檔後的 BF16 無損展開值另行產生 [Q8_0 區塊](../src/cpu/quant/q8_0.rs)。只處理八層路由專家 down，先驗 [Z08 摘要](design/02-gguf.md#z08-量化邊界與固定對照)和 [K08 布局](design/04-experts.md#k08-混合量化的來源與布局)，再一次換入並釋放原 down。選中專家時才解碼該專家的 1,024 個值，用 FP32 矩陣向量乘法。沒有 Q8 整數乘加、跨列拼塊或靜默回退。`tiny infer`、模型來源 ID、原始檔案都不變；測試模式不提供轉檔或正式 GGUF 載入。

**對照。** [quant.py](../tests/reference/quant.py) 從原始 BF16 以 NumPy 計算碼字，從儲存的 FP16 比例重建矩陣。先在上游 CPU 模型產生 FP32 與混合精度答案，再啟動 Rust 測試讀回候選，不傳入 Python 碼字。按層、專家、列、塊比對 8,192 塊的 34 bytes 與解碼數值；256 個 down 矩陣都驗固定非對稱向量。四個短前綴為 `[42]`、`[7,0,42]`、公式前 32 和 39 列。核對每個末列的全詞表、路由及主要層輸出，再以公式前 32 列做八步貪婪生成。同精度浮點允差 `atol=rtol=1e-5`，專家與生成 ID 必須相等；與 FP32 的差異另報。

**測得範圍。** 本機八層共 278,528 bytes，K08 布局 `93970b45353bb938341db0f3f373790b6da888dbc80f886c88d9b1c4a5122b1b`。混合圖同精度最大 logits 絕對差 `5.0292e-8` 以內。與 Rust FP32 基準相比，四筆最大絕對差 `4.3512e-6` 以內，四筆最高分 ID 和 32 組專家集合均未變。單一圖的權重有效常駐量由 19,701,912 降至 18,931,864 bytes，不含轉換、參考副本、解碼暫存、KV 或驗證輸出，不是程序 RAM 實測。長序列 FP32 測試不可當作混合長序列通過。

**派送。** [K07/X04 測例](../src/planner/kernels.rs) 檢查 schema 2 兩份完整外層向量與雙端核心欄位。按前七欄排序、拒絕漏端、重複鍵、未指定端；改核心名須改變計畫摘要。只用合成目的地，不代表 GPU 能力或跨卡執行。

## PLE 與四路 HC 檢查

使用已啟用 Rust 工具鏈的 PowerShell，在專案根目錄執行。Python 使用專案外的隔離環境；正式 CLI 不需要 Python。

```powershell
cargo test --release --frozen --no-default-features --lib ple_impulse
cargo test --release --frozen --no-default-features --lib ple_hc_boundaries -- --ignored
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry\ref312\Scripts\python.exe'
& $py -I tests/reference/check_ple_hc.py
if ($LASTEXITCODE) { throw 'PLE/HC comparison failed' }
```

[Rust 診斷](../src/runtime/executor/diagnostics/ple_hc.rs) 讓十個 ID 分別整段、9+1、3+3+4 提交，逐列對照同一建置的觀察資料。序列含合法 0、248046、248044 與上界 248319。單通道脈衝另驗卷積在 0、3、6、9 的響應。四路探針每次只啟用一路，個別檢查八層的注意力與 MLP 混合、注入門及末端混合。

[NumPy 重算](../tests/reference/check_ple_hc.py) 在子程序設定 `LF_PLE_HC=1` 讀取測試專用輸出。從原始 BF16 權重、ID 和實際注意力及 MLP 分支輸出重建混合路徑；不採用 Rust 殘差作為下一層輸入。依數字順序拼接 128 片，檢查整表及 `[7,0,42]` 頭序摘要，逐列核對查表索引、BF16、解碼、正規化 K/Q、value、分數、門控、卷積輸入、九列歷史、卷積輸出與 HC 入口。整數精確比較，浮點 `atol=rtol=1e-5`。

負例只修改觀察值副本：交換分片 2/10、誤用填充取代 0、遺失或擾動卷積歷史、錯誤門控、殘差與末端輸出。這是 RAM 單算子與短序列分塊驗證，不是獨立重算所有注意力及專家分支，也未涵蓋磁碟查表、混合量化或 CUDA。

## MoE 單算子重放

以 [check_moe.py](../tests/reference/check_moe.py) 直接解碼固定 Safetensors 的 BF16，從 Rust `--trace` 每層的 `mlp_input` 開始，用 NumPy FP32 重算 32 專家全體 softmax、穩定前八名、重新正規化、gate/up/down 和共享專家門控。只取實際輸入，不用候選的專家 ID、權重或輸出生成參考值。此測試不能驗證 `mlp_input` 前的計算，也不能單獨判定內部每一筆投影正確。

```powershell
# 專案根目錄；本機隔離環境，其他電腦請用上節的 $py。
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry\ref312\Scripts\python.exe'
$exe = '.\target\cpu\x86_64-pc-windows-msvc\release\layerferry.exe'
& $py -I tests/reference/test_moe.py
if ($LASTEXITCODE) { throw 'MoE negative controls failed' }
& $py -I tests/reference/check_moe.py --model models/Tiny-Qwen4 --exe $exe
if ($LASTEXITCODE) { throw 'MoE mismatch' }
```

使用固定公式的 1 至 39 個 token 前綴，分別取末列的八層。專家索引及順序須完全相同。權重及輸出的相對容差 `1e-5`，絕對容差分別 `1e-7`、`1e-8`。這是額外局部檢查，不更動端到端容差。負例包含漏層、錯誤專家、權重與輸出偏差、共享或路由分支歸零。對照資料只在記憶體內變動。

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

**v0.1.0 驗收界線。** 這次跑通固定 ID 的單序列 CPU。4,096＋128 為合成提示加自由生成，與設計中的強制續段和正式自然提示分開。尚待完成逐算子和全列診斷、強制重放與停止注入、完整故障矩陣、混合量化及正式 T09 報告。CUDA、正式雙片、文字分詞、磁碟查表和跨裝置分配尚未啟用。

## v0.1.1 重放與停止測試

準備根目錄 Tiny 三檔後，在專案根執行：

```powershell
cargo test --release --frozen --lib diagnostics
cargo test --release --frozen --lib diagnostics -- --ignored
```

第一行不需模型，檢查提示、續段及容量不足（39、4,223）的拒絕條件。第二行使用實際權重與同一 CPU 執行迴圈。依 [第 01 章](design/01-modules.md) 的固定公式，測試如下：

- `tiny_replay`：32+8，分塊 1、4、8、32，分別驗 39、15、11、8 次 forward。第 4 次觀察注入停止 ID，仍按續段推進。末列全詞表與直接輸入前 39 個 ID 的結果完全相符，705 留待送回。
- `tiny_stops`：32+8，自由生成對照無停止；兩個停止 ID 分別注入第 1、4、8 次，檢查輸出前綴、停止原因及處理位置。
- `tiny_long`：4,096+128，分塊 512。核對 135 次 forward、4,223 個位置、128 個強制結果及尾端 6,297，不列為自由生成。

只在 `cfg(test)` 編入；保留每票原始最高分與 ID，不改正式 CLI。這是同引擎狀態核對，不是新一輪獨立數值對照。v0.1.1 尚未涵蓋長序列停止注入矩陣、全列診斷、故障恢復與正式套件報告。

## v0.1.3 GDN 與 QSA 狀態核對

舊版只保留未滿四列的索引鍵總和，無法區分同和不同序。現在兩個 QSA 層各保留 0 至 3 個原始鍵及絕對位置。第四列抵達後依原本 FP32 加法順序取平均、正規化，再以區塊首列位置旋轉。這是執行中記憶體的狀態，不是存檔或跨程序續跑。

準備固定三檔，在可用 Cargo 的 PowerShell、專案根目錄執行：

```powershell
cargo test --release --frozen --no-default-features --lib state_boundaries -- --ignored
$py = Join-Path $env:LOCALAPPDATA 'LayerFerry\ref312\Scripts\python.exe'
& $py -I tests/reference/check_state.py
if ($LASTEXITCODE) { throw 'State replay failed' }
```

- [Rust 狀態測例](../src/runtime/executor/diagnostics/state.rs) 逐列提交至 2,053。從位置數 3、4、5、6、7、8、255、2,051 複製記憶體狀態，追加至 4、8、8、8、8、9、257、2,053。先於提交前回傳取消錯誤，驗舊狀態未變；再重試並與逐列路徑比對 GDN、KV、索引與 PLE。測的是提交回滾，不含 OS 中斷、磁碟或跨裝置故障。
- [NumPy 狀態重算](../tests/reference/check_state.py) 自行啟動 Rust 測試，在子程序內設定 `LF_STATE_TRACE=1`，只從測試標準輸出取前 39 個位置。從固定 BF16 權重、空狀態與每層實際注意力輸入開始，獨立計算六層 GDN 的三列卷積歷史和八頭循環矩陣，以及兩層 QSA 的 K、V、壓縮鍵、尾鍵和絕對位置。未使用 Rust 快取推算下一步。位置須完全相同，浮點使用 `atol=rtol=1e-5`。另逐項破壞第七列的七種狀態，確認能指出首個差異。
- 此處的輸入取自 Rust，不是整圖獨立驗證。正式 CLI 不會輸出這些內部狀態。測試二進位與正式 CLI 的數值對照分開留證。

## v0.1.2 全列診斷

```powershell
cargo test --release --frozen --lib all_rows -- --ignored --nocapture
```

使用固定 Tiny 三檔、Rust CPU FP32。對 32+8 重放，先從空狀態重算長度 1 到 39 的各個前綴，保留每個末列。再分別以 C=1、4、8、32 在同一序列推進。測試額外投影每列，不多送回 token。核對 39、15、11、8 次 forward，以及每組八個強制結果、零自由輸出和尾端 705。

逐位置核對 PLE 列、八層注意力輸入輸出、QSA 選列、MLP 輸入輸出、專家及權重、殘差、末端隱向量及 248,320 個 logits。數值要求同建置直接相等。刻意改壞參考副本，驗證先報 `row 9 layer 3 experts[2]`；修回後再報 `row 15 logits[17]`。索引從 0 開始，差異在該票提交前回報。

這個測試只比較可觀察的計算結果，沒有逐項比對內部 KV 或循環矩陣。共用 Rust 算子的錯誤可能兩邊相同；不能取代獨立 Python 參考、單算子數值驗證或工作站報告。

## v0.2.8-dev.46

`tests/reference/qsa_native_trace.py BASE OUT` 擷取原生 PyTorch CPU 在第 3／7 層的分數、實際選列及同一分數截掉遮罩後的選列。保留原生 forward 不變，獨立驗證 282 筆既有 FP32、Q8 及 Y03 位置。涵蓋 2051–2053 冷跑／分段、512 列分段一路到 4096、及單列續段到 4223；尾列仍不參加完整組 top-k。`--audit` 重算附件摘要、因果遮罩、嚴格高分組與同分交換。

Windows x64、固定 Tiny 三檔、PyTorch 2.14.0+cu126 CPU 單執行緒：FP32 和 Q8 各 4,358 筆，兩者各 249 筆分界同分、239 筆僅移除遮罩便換組。第 2,052 列、第 7 層實際落在寬度 640，中間 127 組僅佔位。以該列相同分數縮成 513，移出第 113 組、換入第 346 組。冷跑與分段另有 FP32 分數差，兩個原因需分開；這不是 Rust cache 已修好，也不是更換原生資格標準。

## v0.2.8-dev.47

`layerferry.exe lab qsa replay` 在 `cuda` 工作站建置內執行 CPU-only 選列實驗，不建立 GPU context，不讀模型，不改 `tiny infer`。Rust 在數值分數上重現 pinned Windows CPU `nth_element` 分割的選中組集合，不嘗試重現回傳槽順序。寬度含未完成及未來組（僅許 `-inf` 佔位），真正可見分數必須有限；一 ULP 不當同分。附 [MSVC STL 授權](third-party/msvc-stl-LICENSE.txt) 及 [公告](third-party/msvc-stl-NOTICE.txt)。MSVC C++ 探針僅供對照，不是執行依賴。

先用 dev.46 的封存資料及外部摘要執行 `tests/reference/qsa_selector_replay.py EXE BASE TRACE OUT_JSON TRACE_SHA256`。可選 `--stl EXE` 加入獨立 MSVC 探針（`tests/support/qsa_msvc_probe.cpp`）。Rust 同時 replay 原視窗、因果前綴及合成負載，與 PyTorch 及獨立 MSVC 探針逐組相同：17,432 筆封存重放、1,632 筆合成測例，另拒絕 7 種不合法封包。這只能證明同一個分數向量上的選列規則，不能據此認定全模型浮點運算或原生 Y03 已相容。

## v0.2.8-dev.48

`cpu-window-msvc-v1` 只在 `lab qsa window-*` 啟用。每列只對已完成的組打分，按排程的承諾視窗加遮罩，再使用實驗選列。序列仍在私有票內更新；尾列、停詞、一般 `tiny infer` 和 CUDA kernel 不改。冷跑診斷將同一完整寬度用於所有內部票，與原生整段分數寬度相同；不聲稱逐算子採用 PyTorch 切法或逐位元相等。

```powershell
& $py -I -X utf8 tests/reference/qsa_native_joint.py $exe $base $out
# 先同版跑完整工作站的 36 格；取其 AUDIT OK 摘要及上面 WINDOW 摘要。
& $py -I -X utf8 tests/reference/qsa_native_joint.py $exe $base $out --joint $workstation $summaryPin $windowPin
```

聯驗分別保留預設、實驗、封存原生與封存穩定的結果。FP32 50 檔分別核對冷跑、分段和整段輸出；Q8 261 個比較使用固定重放與實際貪婪觀察，既有冷／暖比較不因實驗而放寬。原生 Y03 先辨認上游資格，另讀既有首差測試第 2,052 列在 513 與 640 組寬度下的候選結果；這不替代完整長例資格。尾鍵沿用原封包及六次取消回滾。`--joint` 重驗同 EXE 的工作站證據並核對實驗附件，不會在證據目錄寫入或放行正式 T03。

實測 `48-final` 的 CPU 視窗對照原生為 FP32 **50/50**、Q8 **261/261**、尾鍵 **12/12**，六次取消皆回滾。Y03 原生在 2052 列的冷跑與分段內部觀察都各自通過數值對照，但第 7 層選中不同組，仍不符合跨分段一致性；上游原生資格沒有改判。穩定選列留在預設路徑，實驗模式不可取代它。僅有已知失敗時聯驗退出 1，證據缺件或摘要錯誤退出 4。

## v0.2.8-dev.48.1

原生 QSA 重放在同一次讀取取得的回執上核外部摘要，再解析與驗證。診斷封包的三個 NPY 1.0 成員先全部核對名稱、形狀、型別、列優先排列及精確長度，才讀取分數與選列陣列；軌跡驗證和回放共用同一讀取器，既有獨立參考不重簽。

先跑 `tests/reference/test_qsa_native_trace.py`，再用新目錄重抓 trace 和封存其摘要、重跑相容選列及 [同檔聯驗](#v028-dev48)。工作站規格為 v33，舊批結果不能借給新 EXE。`stable-index-v1` 保持預設，原生 Y03 分段差異仍獨立列為失敗；不放行正式 T03。

## v0.2.8-dev.48.2

工作站規格 v34。聯驗先核各選列方式的實測結果，再核合併觀察和上游相依的有效狀態。實測數值不符仍退出 1，只有受阻而無實測失敗才退出 3，證據矛盾、缺件或摘要不符退出 4。既有原生失敗照實保留：不以 `cpu-window-msvc-v1` 的實驗命中取代原生資格。

原生軌跡稽核使用同一次讀到的回執發布摘要；診斷不寫入參考批或工作站歷史批次。工作站批次回執限 16 MiB，撤銷授權採核對外部摘要的同一份內容；封存的原始回執不改寫。候選與 C++ 探針先解析為絕對檔案路徑，之後以同一路徑取摘要及執行。

先跑 `tests/test_workstation_batches.py`、`tests/reference/test_qsa_native_trace.py` 和 `tests/reference/test_qsa_native_joint.py`，核對穩定方式單獨失敗、受阻尾鍵、錯誤摘要、限定讀取及輸出範圍。再依 [dev.48 同檔方法](#v028-dev48) 用新目錄完整重驗；僅使用固定 Tiny 三檔及釘選參考，不沿用舊 EXE 的觀察或放寬容差。
