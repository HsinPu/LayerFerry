# CUDA 隔離實驗

## v0.2.8-dev.48.4

工作站規格 v36。Z07 讀取選列時，完整組必須四列齊全，尚未成組的應見尾列也不能漏。結構破損不得記為數值 FAIL；合法完整組選錯則照原規則保留一次實測差異及下游受阻，不修改容差。

原生 QSA 的共用輸出檢查涵蓋整個封存批次及各診斷實際讀取的釘選來源；特別核對穩定 FP32、穩定 Q8 與尾鍵目錄解析後的位置。只讀稽核不寫入。用拋棄式完整組／殘缺組控制與暫存 Windows junction 回歸，再執行新版同檔重驗；不提升 T02、T03 或發布資格。

## v0.2.8-dev.48.3

工作站規格 v35。Z07 子程序成功退出後，尾鍵或選列與獨立參考不符時，保留實測 FAIL 和可定位的差異。原生尾鍵可另跑診斷，但該格的有效狀態為 BLOCKED，`blocked_by` 指向 Z07。原始觀察由稽核重算；數值失敗退出 1，缺列、格式錯誤或證據不完整仍退出 4。T09 以同套件各批的實測 PASS／FAIL 判斷 FLAKY；受阻狀態保持受阻，未執行的項目不投票。

原生 QSA 三個寫入入口共用新輸出路徑檢查，解析參考批根及釘選葉目錄，包含 Windows junction。工作站啟動先解析實際 EXE 並核對指紋，與後續子程序採用同一路徑；不變更推論路徑、容差或 CUDA 裝置條件。

先跑 `tests/test_workstation_suite.py <同版EXE>` 與兩個 QSA 回歸測試，再用新目錄重跑下節同版工作站命令。以完整回執目錄跑矩陣及 T09 測試；再用已留的外部摘要重跑 `--t09`。Z07 的數值差異控制使用拋棄式證據，不修改參考或已封存批次。正式 T02、T03、release 均不由這個子集放行。

## v0.2.8-dev.45

Windows x64、固定 Tiny Qwen4 三檔、`cuda` 工作站 EXE。沿用 dev.42 的外部參考、兩套 Y12 安裝、CPU 子程序及兩張 RTX 2080 Ti 的可見集合。逐卡八步是另跑的實驗。各版本使用相符的 EXE 與腳本。

- dev.43：`workstation_matrix.py` 逐一核對 36 個必要案例、重複數、證據索引與有向依賴。Z07 先於原生尾鍵。相依項不通過時，`observed` 保留真實診斷，`status` 只能是 BLOCKED，`blocked_by` 指向直接上游。缺檔、重複、循環及未知案例均拒絕。
- dev.44：`--rerun PRIOR_JOB PIN` 在不同的新目錄完整執行，保留原套件、目錄路徑、磁碟及檔案 ID、外部摘要、狀態和嘗試順序。每條顯式鏈最多 16 個前身；不重用任何成功子項，不自動搜尋其他獨立輸出。稽核逐批重算，再檢查撤銷與摘要。`--revoke PIN REASON` 僅供明確授權撤銷該批，原因限 `damaged`、`invalid`、`withdrawn`；待發布標記亦拒絕使用。原證據不覆寫，依賴舊批的鏈重驗時一併失效。不保證管理員刪除所有撤銷記錄後仍可檢出。
- dev.45：`--t09 PIN` 只讀稽核，輸出 JSON，將目前各格狀態、整條鏈各次失敗、第一個失敗（按批次及明列順序）、受阻及同一格成敗交錯 FLAKY 分開。退出 1 是有數值失敗，3 是僅受阻，4 是證據或執行異常。即使子集退出 0，仍不開啟正式 T03 或 release。不得把穩定模式當作原生相容。

```powershell
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v45"
# 取該版首次執行的 AUDIT OK 外部摘要為 $pin。報告不可寫入被稽核目錄。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v45" --t09 $pin
& $py -I tests/test_workstation_matrix.py "$job/v45"
& $py -I tests/test_workstation_batches.py
& $py -I tests/test_workstation_t09.py "$job/v45"
# 另跑完整診斷時，選擇未建立的同層新目錄：
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v45-retry" --rerun "$job/v45" $pin
```

## v0.2.8-dev.42

Windows x64、固定 Tiny Qwen4 三檔、工作站 `cuda` 建置。以下皆為 CPU 前置診斷；兩張 RTX 2080 Ti 的逐卡八步為另一組實驗。使用與 dev.39 相同的外部參考、兩套離線環境、建置及子程序限制。每版用對應 EXE 和檢查器；全新目錄、另存摘要、失敗不得覆寫。

- dev.40 `lab y06 mapped`：載入完成後在私有模型副本，對八層的專家 0 和 31 逐一作 gate 轉置、錯誤跨距取值、gate/up 互換。用固定八維輸入重跑 gate 與實際 routed expert，NumPy 由來源 BF16 獨立核對各故障輸出及 gate 首差。還原後逐值重驗。另將 PLE 的 128 片按數字字串字典序重排，核 16 個實查值，還原後 `[42]` 再生成。與 dev.38 純觀察表的故障不同，未改權重原檔。
- dev.41 `retention-io`：從同版 `z05.log` 取真實資料，沿用 Z06 `Writer`。子程序先封存事件，再於暫存檔寫入一半且 fsync 後以 73 退出。只允許未發布的半份暫存檔，禁止正式名稱。另驗短寫、注入 ENOSPC 及可用配額少一 byte；重用目錄須拒絕，於新目錄重跑比對全部位元。不是實體硬碟耗盡、斷電或原地續寫。
- dev.42 `lab z07 native`：兩個獨立 Python CPU 子程序各自建模、取 `get_compression_tail`，分開原生和穩定選列。輸入 `[1,4,160]` 的有效行及零填充，固定層 3、7，128 個原始鍵值、16 個 cos、16 個 sin。只接受已鎖定的實驗封包與匹配的本機前綴。4/5/7→8、6→9、255→256、2051→2052。每次在私有狀態完成計算後、發布前注入取消，檢查未提交的歷史，重新匯入並比較正常續算、選列和壓縮鍵。另驗基數、軸序、精度、層序、填充、原始鍵及角度錯誤。兩上游輸入尾鍵位元相同；2052 原生選列不同與層 7 新壓縮鍵超差仍記 FAIL。這不是任意原生快取匯入或實際主控台中斷。

```powershell
& $py -I tests/reference/test_retention.py
if ($LASTEXITCODE) { throw 'writer controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v42"
# AUDIT OK 只表示證據重驗成功；保留首次外部 $pin 與 exit 1 的數值失敗。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v42" --audit $pin
& $py -I -X utf8 tests/test_workstation_recovery.py "$job/v42"
```

## v0.2.8-dev.39

Windows x64，`cuda` 工作站建置，Tiny Qwen4 固定三檔。子程序在 CPU 驗證，兩張 2080 Ti 的逐卡八步是另外的實驗。

- dev.37 `bad-source`：於工作區新建非連結副本，執行同檔 `tiny infer`。測缺權重、截斷、改一位元、變更維度、互換兩份設定、變更模型設定和生成設定。檢查退出碼、錯誤種類、無部分生成；前後乾淨副本輸出相同並核原件未改。這是推論載入路徑，並非每個錯檔都走監督驗檔入口。
- dev.38 `view-faults`：先用獨立來源核 `y06.log`，再複製視圖，八層各驗轉置、兩種步幅、來源區間、第一及最後專家 gate/up 對調。另測字典序、漏項、重複、PLE 重疊及 BF16 摘要。每項驗首次拒絕位置並重驗乾淨結果。只證明比較器會攔截，不是讓損壞權重通過載入後計算。
- dev.39 `lab t02 rows`：先執行原請求，再按票從空狀態重放所有列。單列、PLE 整段及 2+1、32+8 強制、32+8 貪婪、4096+128 強制，PLE 另切不另計獨立案例。長例 135 票、4,223 個已處理位置，最後指定 ID 6297 未送回。檢查末列與原請求一致、強制票邊界與實際觀察一致。保存逐列 residual、hidden、最佳 ID、分數與整個 FP32 詞表摘要，逐列釋放 logits；Python 從固定權重重算 mixer，依觀察到的 hidden 逐通道重算 LM Head，驗全部位元摘要。這不是每列都以獨立上游模型從頭計算。與自由生成及效能測試分列。

使用 dev.36 的外部來源、離線環境與建置流程；每版腳本配原 EXE，首次使用新目錄。保留原始回傳碼和外部摘要。`AUDIT OK` 加 exit 1 代表證據成立但有數值失敗。

```powershell
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v39"
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v39" --audit $pin
& $py -I -X utf8 tests/test_workstation_rows.py "$job/v39"
```

## v0.2.8-dev.36

固定 Tiny 三檔、Windows x64、工作站 `cuda` 建置；只在 CPU 子程序驗以下案例，另跑兩張 RTX 2080 Ti 各自八步。建置沿用 dev.12，外部環境與參考沿用 dev.33。`--audit` 重新讀取原始附件並比較，不能拿其他版本的 CLI 或 lib-test 代替。

- dev.34 `lab z05 dispatch`。FP32、專家 down Q8_0 各跑 39 列實際 MLP 輸入、八層及第 0、4 層固定探針。以 32、24、16 作本地專家分界，測雙 CPU 端輸入去重、逐 slot 回覆、共享分支、逆序分片合併；`check_dispatch.py` 用 NumPy 重算。另在第七層（從 0 計）漏一個回覆，上一列狀態不可被覆蓋，補跑須與冷算狀態封包一致。這不是 CPU/GPU 傳輸或吞吐量測試。
- dev.35 `lab z06 retention`。依第 03 章兩種固定長度計算工作區、樣本、事件、終態及暫存，與 `retention.py` 獨立對照。每組七種條件含剛好、三種少 1 byte、剩餘為零、雙重不足及一般配額。長例兩路逐票全頁光狀態即超過 2 GiB。僅模擬容量判定，未填滿硬碟，也不等於限制實際程序 RSS、顯存或整個工作站套件的動態配置。寫入中斷另跑 Python 測試。
- dev.36 `lab z07 tails`。沿用 `v019-y07-01/reference-v2` 上游和公式輸入、第 3、7 層。把有效尾列轉成 128 個 raw key 加各 16 個 cos、sin，帶絕對位置，再還原至私有副本。4/5/6/7→8、6→9、255→256、2051→2052，比對有效鍵、角度、新分組與實際選列。位置錯位、先旋轉、重複鍵、交換 cos/sin 需拒絕。原狀態保留；使用既有尾鍵作已知答案，不是讀取第三方原生執行環境的快取，也不替代真正取消測試。

```powershell
. ./.local/activate.ps1
& $py -I tests/reference/test_dispatch.py
if ($LASTEXITCODE) { throw 'dispatch controls' }
& $py -I tests/reference/test_retention.py
if ($LASTEXITCODE) { throw 'retention controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v36"
# 首次選未建立目錄，保留 AUDIT OK 後的 $pin；1 仍是數值失敗。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v36" --audit $pin
& $py -I tests/test_workstation_boundaries.py $base "$job/v36"
```

## v0.2.8-dev.33

Windows x64，固定 Tiny Qwen4 三檔與 `cuda` 工作站執行檔。下述是 CPU 診斷；兩張 2080 Ti 各自八步生成另外驗。一般 CPU 建置不開放 `lab`。

- dev.31 `lab y07 head`：只接受由 `v0116-head-01/head-ref` 導出的四種固定封包。隔離與串接各比九列 × 248,320 分數，另驗貪婪、停止分數與零向量同分。換用 embedding 在第 0 列、ID 0 首差；錯用上一列在第 3 列 hidden 通道 0 首差。`--audit` 從保存的 FP32 陣列重算，不只查報告狀態。
- dev.32 `lab y07 stops`：固定輸入 `LF-STOPS-V1`，32 個提示、chunk 8，無注入基線及 248044、248046 各在 1、4、8 步改選。只在 argmax 後覆寫選擇，並非模型自然停句。最後一步 EOS 優先，不回送停止 ID。另在私有權重副本讓最後一列溢位，驗兩列交易失敗時保留位置 1、重試至 3。比對狀態封包（含 logits）、PLE 歷史及從頭執行結果，未聲稱跨程序恢復。
- dev.33 `y07-replay`：清單依賴九組檢查。以同檔 `tiny infer`、相同 32 個輸入、切段 1/4/8/32 各生成八步，逐步核 ID、位置、FP32 分數位元與轉發次數。這是自洽檢查，不是獨立全詞表對照。`y07_subset.formal_t02` 保持 false。

沿用 dev.30 前置來源與隔離 Python；`$job` 內需保留兩套 Y12 環境。首次使用未建立的輸出目錄；另存 `AUDIT OK` 的摘要再重驗。exit 1 表示數值失敗，不得當作通過。

```powershell
& $py -I tests/reference/test_head.py
if ($LASTEXITCODE) { throw 'head controls' }
& $py -I tests/test_workstation_stations.py $exe
if ($LASTEXITCODE) { throw 'station controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v33"
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v33" --audit $pin
```

## v0.2.8-dev.30

`tiny-prerequisites-v12` 到 `v14` 分版接入以下 CPU 站。使用工作站版 `layerferry.exe`，從專案根執行；對照器使用 `--workstation` 時不呼叫 Cargo，沿用原始參考。只允許固定層、模式及封存輸入；未知封包在解碼及載入前即拒絕。一般 `tiny infer` 不取得注入權限。未指定工作站執行檔時仍用舊 lib-test 路徑。

- dev.28 `lab y07 qsa`：`v019-y07-01/reference-v2`，原始及公式輸入各測第 3、7 層，分隔離與站內串接。各路在 23 個前綴逐項核對 23 個欄位。四條串接路徑逐列檢查排序、因果、選取長度，對照 8,212 個遮罩的分路摘要，不將每個遮罩算作全欄位快照。2051、2052、2053 的可見列數依序為 2051、2048、2049。另在參考資料上驗比較器的錯誤定位。
- dev.29 `lab y07 moe`：`v0114-moe-01/moe-ref`，檢查八層路由、前九名、重正規化、各 slot 的 gate／up／down 與共享專家。隔離與站內串接各 64 例；比較器對各層注入漏分母、交換 gate/up、重複共享輸出。Rust 另用凍結 scale 歸零驗證隔離，不將修改後的答案作基準。
- dev.30 `lab y07 ple`：`v0115-ple-01/ple-ref`，原始及公式輸入各 10 列。隔離、整段、9+1、3+3+4 共八組正常檢查。後兩種切法核整段輸出與歷史完全一致。調換第 0/1 分片應在第 0 列 `bits` 首差，誤將合法 0 當分隔應在第 1 列 `window` 首差。只操作記憶體副本，不改來源。

Windows x64，固定 Tiny 三檔，兩張 RTX 2080 Ti 各自跑既有八步實驗。以上不代表雙卡協同、磁碟查表或 GPU 逐站通過。沿用 dev.12 建置、dev.14 雙離線環境、dev.27 及本節參考來源；每版使用對應的腳本及 EXE。

```powershell
& $py -I tests/test_workstation_stations.py $exe
if ($LASTEXITCODE) { throw 'invalid station input accepted' }
foreach ($t in 'test_qsa','test_moe_stages','test_ple_stages') {
    & $py -I "tests/reference/$t.py"
    if ($LASTEXITCODE) { throw $t }
}
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v30"
# 另存 AUDIT OK 的 $pin；數值失敗仍回 1，證據異常回 4。請勿覆蓋原目錄。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v30" --audit $pin
```

## v0.2.8-dev.27

`tiny-prerequisites-v9` 至 `v11` 依序新增工作站 CPU 固定站；使用版本相符的檢查器。`lab y07 hc`、`lab y07 rope`、`lab y07 gdn` 僅由檢查器供應已鎖定的操作數，驗長度和摘要後才解析；不是一般提示詞介面，亦不放行 CUDA 或其他架構。HC、GDN 不帶 `--workstation` 時保留原有 lib-test 流程，禁止用其結果代替工作站。

- dev.25 HC：`v0113-hc-01/hc-ref`。每層兩站加輸出混合，共 17 站。每站四列上游與五個合成案例，隔離與站內串接各 153 例、22,896 個值。另逐站改 gate 或末站 coeff，核 17 個局部變化與其餘輸出不受污染。串接指站內階段，非 17 站全部端對端。
- dev.26 RoPE：`v019-y07-01/reference-v2` 的 3、7 層上游與公式輸入。從位置 0、1、255、256 取查詢、鍵與索引查詢，352 個向量；配對 `(i,i+8)`，後綴原始位元不變。人工 `(1,2,3)` 另與 FP64 複數旋轉核對，交換軸與重設位置皆驗首差。最大絕對差 2.38419e-7。只驗旋轉算子，不代表完整 QSA 或多媒體能力。
- dev.27 GDN：`v0110-gdn-01/gdn-reference`。6 層 × 2 類輸入 × 3 模式，每例 39 列、22 欄。整段與切成 3、1、4、1、30 的 12 對結果逐位元核對。倒置卷積、漏歷史及隔離干預各 6 例。Rust 檢查層、模式、輸入摘要的組合；故障只作用於獨立程序。重驗從 `.f32` 附件重新比對，不能以摘要總數補缺列。

Windows x64、Tiny 固定三檔；兩張 2080 Ti 只作裝置列舉與另跑八步實驗。沿用 dev.12 工作站建置與 dev.24 的外部來源；`$job` 內已有 `a` 和 `b` 安裝，子目錄不可重用。

```powershell
& $py -I tests/test_workstation_stations.py $exe
if ($LASTEXITCODE) { throw 'packet controls' }
& $py -I tests/reference/test_hc.py
if ($LASTEXITCODE) { throw 'HC controls' }
& $py -I tests/reference/test_gdn.py
if ($LASTEXITCODE) { throw 'GDN controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v27"
# 另存 AUDIT OK 的摘要為 $pin。1 表示數值未過；4 表示證據不完整。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v27" --audit $pin
```

## v0.2.8-dev.24

- dev.22：`Session<P>` 管位置與整段提交，`TinyState` 管 PLE、六組 GDN 與兩組 KV。提交前後由 payload 檢查狀態；錯誤只丟棄私有分支。GPU 整圖先核 sm_75，打包前再核實際裝置能力、固定設定檔摘要、Qwen4 MoE、詞彙、層數、隱藏維度與 BF16。現有 CUDA 固定布局不因此變成一般模型介面。
- dev.23：`tiny-prerequisites-v7` 以 `lab y06 views` 觀察 CPU 真實 `Weights` 讀取路徑，記錄來源範圍、形狀、兩端 byte 步幅、邏輯配置名稱、偏移、轉換類別及目的摘要。對照固定 CSV 和獨立 NumPy 展開，398 筆來源、334 筆啟用、64 筆未啟用；核 128 個 PLE 分片數字序與 768 個 gate、up、down 子區間。七種錯置由 `test_workstation_views.py` 在副本驗證，並非算子故障注入。19,701,912 bytes 是權重預算，非實測峰值。範圍止於角色數學轉換前；未涵蓋全部執行時別名、存活區間或 CUDA 打包。
- dev.24：`tiny-prerequisites-v8` 加入依賴 Y06 的 `lab y07 norm`，僅收固定 592832 bytes 與指定 SHA-256 的凍結輸入及合成權重，不收答案。使用獨立載入的 Tiny CPU 圖，查列 0、42、248319 並拒絕 248320，分開驗原始與合成嵌入、逐站隔離與 42/59/76/93 四列冷啟動串接。34 個 RMSNorm 站、450 次實際呼叫，另有錯列及漏 epsilon 共 35 個控制；額外拒絕截短、加長、單 byte 變更。重驗從封存的原始輸出重新計算，不重新執行候選。此為 CPU 首批而非全部 Y07。

沿用 dev.12 建置、dev.14 兩個離線安裝與 dev.18 工作站參考包；dev.24 另需 `$base/v0111-norm-01/norm-reference`（reference.json SHA-256 `85e07ec9b243cb47d10378a4c5a35bd8cea27363f21f6fcfcc1a7741294b53c5`）。Windows x64、固定 Tiny 三檔、雙 RTX 2080 Ti 僅列舉和另跑逐卡八步。預設 CPU 執行檔不接受實驗命令。

```powershell
& $py -I tests/test_workstation_views.py $exe
if ($LASTEXITCODE) { throw 'Y06 controls' }
& $py -I tests/reference/test_norm.py
if ($LASTEXITCODE) { throw 'Y07 controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v24"
# 保存 AUDIT OK 後的外部摘要 $pin；數值失敗仍回 1，證據不完整回 4。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v24" --audit $pin
```

重跑須用新目錄。要重驗舊版須使用相同版本的原始碼、EXE、原路徑及原始封存摘要，不改版號補票。

## v0.2.8-dev.18

`tiny-prerequisites-v6` 新增 `y11-long`，依賴 `y11-short`。沿用 dev.12 工作站建置及 dev.14 雙安裝，另需 `v015-y11-long-01/q8-native` 與 `q8-stable` 兩份固定參考。比較器啟動 `lab y11 long`；只讀 Tiny、同一工作站 EXE 的 CPU 路徑，不接受外部提示詞或換權重。`--workstation` 省略則沿用 CPU 測試版；兩者不可合併計次。每個選列組獨立報告；原生失敗時保留穩定組並將整體標失敗。

```powershell
& $py -I tests/test_workstation_suite.py $exe
if ($LASTEXITCODE) { throw 'suite controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v18"
# 原生數值失敗時有完整摘要仍回 1；證據異常回 4。保存外部摘要為 $pin。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v18" --audit $pin
& $py -I tests/test_workstation_q8_long.py $exe $base "$job/v18/y11-long"
```

Windows x64，雙 2080 Ti 列舉、工作站 EXE `81b4fad1409d3926f42c1ae2a9b6d976f17a374fccde7543a70e05c0dee6c1bb`。五個獨立前綴，4096 列分 512 預填；Q8 固定續段與貪婪各 128 個觀察點，均處理至 4223、135 次 forward。另跑 FP32 固定續段，128 次首選 ID、1024 組專家集合未變，logits 最大絕對差 0.00010165712。跨精度差非合格門檻；同精度穩定 261/261，原生 256/261（prefix 2052、2053；force 4132、4191、4220）。兩次同檔報告摘要一致；測試版多輸出 PLE 診斷欄，另比 389 筆共同 61 欄完全一致。這不是 GPU 量化、全歷史快取或效能驗收。

## v0.2.8-dev.17

`tiny-prerequisites-v5` 加入 `y11-short`。沿用 dev.12 工作站建置及 dev.14 雙安裝。`lab y11 short` 僅從專案根讀固定 Tiny；CPU 先建立兩份引擎作對照，僅其中一份的路由專家 down 換成 Q8_0，逐專家展開到 FP32 暫存。沒有 GPU Q8 kernel、一般 CLI 量化開關或 GGUF 載入。獨立檢查器先算 NumPy 碼字及上游 FP32／混合答案，才執行工作站。只有 `y11-short/capture.bin` 使用 32 MiB 單檔上限（含兩組完整詞表十六進位值）；其他驗檔仍 16 MiB，整體預算不變。`--audit` 查封存、編碼、解碼及身分；完整數值重算另跑 replay。

```powershell
& $py -I tests/test_workstation_suite.py $exe
if ($LASTEXITCODE) { throw 'suite controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v17"
# 另存 AUDIT OK 後的 $pin，數值失敗仍回 1；無完整資料回 4。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v17" --audit $pin
& $py -I -X utf8 tests/test_workstation_q8.py "$job/v17/y11-short"
```

Windows x64、雙 RTX 2080 Ti 只供清單列舉與另外的八步實驗；工作站 EXE `60f65ae339f6df0c54be9d4e51bccd41795a8d1c292bcece87da68a97c8e7ee8`。8,192 塊、256 矩陣、四個前綴、八步自由生成通過。混合 logits 對同精度參考最大絕對差 5.96046e-8；相對 FP32 的四個末列最大差 4.33065e-6，argmax 未變，32 組路由集合未變。down 從 1,048,576 降至 278,528 bytes；單引擎權重預算 19,701,912 → 18,931,864 bytes，不代表實測程序 RAM 峰值或顯存。不可推論長序列或正式大模型品質。

## v0.2.8-dev.16

工作站 `tiny-prerequisites-v4` 分開審核 Y03 短長兩種序列與兩種選列，共四個資格分支。沿用 dev.12 工作站建置與 dev.14 的兩份離線安裝。固定來源 `v017-z06-01/b2-short-native`、`b2-short` 分別對應原生、穩定短例。工作站 `lab y03 short` 僅供檢查器啟動的 CPU 管線，不接受長例握手。短例固定前 32 列預填，分段 1、4、8、32；再逐列處理 7 個指定 ID，並非自然生成。九項狀態與無快取重算逐位置核對。刻意在 c4 第二列重送前一筆 ACK，未提交整段，該序列位置為零；長短握手對調及錯置參考包均拒絕。

```powershell
& $py -I tests/test_workstation_stream.py $exe
if ($LASTEXITCODE) { throw 'stream controls' }
& $py -I tests/test_workstation_suite.py $exe
if ($LASTEXITCODE) { throw 'suite controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v16"
# 另存 AUDIT OK 所印摘要為 $pin；重驗使用原目錄。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v16" --audit $pin
```

Windows x64、雙 RTX 2080 Ti、固定 Tiny，工作站 EXE `0ab47bd6f0d4d9af9151e99c17bbe92a0fcf67ea636aa6ab211a2c541b2d0ca3`。短例各 156 筆觀察、39 個位置、73 次提交，最大狀態絕對差 9.536743e-7；兩組分段與位置配對後的候選摘要全部相同。長例穩定 278 筆通過；原生參考在 2052 失敗，禁止啟動該長例候選。FP32 stable 50/50、native 48/50；重驗 exit 1 是數值未通過，非證據缺失。另跑兩卡各八步，不等同 GPU 狀態驗收。

## v0.2.8-dev.15

沿用 dev.12 工作站建置及 dev.14 的雙安裝方法。`tiny-prerequisites-v3` 加入兩個分別依賴 Y03 上游資格的 Rust 長例，驗收與獨立重驗均核對資格、工作站 EXE、比對器及事件附件。舊 schema 3 子集不能改標。直接使用同一工作站 binary，非 lib-test；`lab y03 long` 是隱藏 GPU 的 CPU 二進位管線，只供檢查器使用。固定 Tiny 與固定序列，沒有任意輸入路徑。起始握手及逐列 ACK 不代表資格，資格由外部檢查器先驗再啟動，失格分支連候選目錄也不可出現。

```powershell
& $py -I tests/test_workstation_stream.py $exe
if ($LASTEXITCODE) { throw 'Y03 rollback control' }
& $py -I tests/test_workstation_suite.py $exe
if ($LASTEXITCODE) { throw 'suite controls' }
# $job 內須有 dev.14 所述的 a/b，輸出使用不存在的目錄。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v15"
# 獨立保留印出的摘要作 $pin；整體 1 為數值未合格，4 為證據不完整。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/v15" --audit $pin
```

Windows x64、NVCC 12.6.85、MSVC 19.44、固定 Tiny，工作站 EXE `dd67f88be8d6fdbfeeb930228f25bdd9bf5f9a9e79057da1af234b1e4d52f845`。固定前綴至 4223，原始切法 135 次提交，額外切段 139 次提交。278 次觀察涵蓋 139 個位置，六個指定前綴另與無快取重算對照。九個狀態欄的最大絕對差 2.861023e-6。第 257 列刻意重送上一個確認，首段未提交、游標仍為零。原生資格在 2052 未通過，Rust native BLOCKED；獨立 FP32 native 48/50、stable 50/50。兩張 RTX 2080 Ti 各跑八步另驗，不算 GPU 全狀態通過。

## v0.2.8-dev.14

`tiny-prerequisites-v2` 更新案例、依賴、兩個 B 包與工具摘要；不沿用 v1 的 suite_id。沿用 dev.12 建置命令和 `$base`、`$py`、`$exe`，須有 `offline-y12-312-01`、`close-v0133-01/refs`、`v017-z06-01/b2-{native,stable}`。使用專案外新的短目錄，虛擬環境是測試輸入，置於 run 外、與 run 同層，不修改系統環境。

```powershell
$job = Join-Path $base ('d14-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
foreach ($side in 'a','b') {
    & $py -I -X utf8 tests/reference/offline_env.py --kit "$base/offline-y12-312-01" --dest "$job/$side"
    if ($LASTEXITCODE) { throw 'offline installation' }
}
& $py -I tests/test_workstation_suite.py $exe
if ($LASTEXITCODE) { throw 'workstation controls' }
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/run"
# 另存 AUDIT OK 後的外部摘要為 $pin，保留 a/b 原位置與初始化清冊。
& $py -I -X utf8 tests/workstation_suite.py $exe $base "$job/run" --audit $pin
```

固定 Tiny 三檔、Windows x64、兩張 RTX 2080 Ti 供身分列舉；前置子程序隱藏 GPU。工作站 EXE `538514a9905b4dbc5695e8e800093276e9625a7ce055535f292ea9f77999f1e2`。T00 雙跑與 P1 後，各模式在兩個 CPython 3.12.10 安裝重建 50 份參考，分別核完整檔案及兩側末列，Python socket 稽核 0 次嘗試，非 OS 斷網。Y03 長例以固定 B 包獨立核六個前綴；穩定 284 事件 PASS，原生第 13 事件於 2052、7_selected_rows 首差而 FAIL，禁止用該 B 包判定 Rust。FP32 比對僅依賴 Y12，改讀本次 a 組重建檔，stable 50/50、native 48/50。兩類檢查分開記錄，不是 Rust Y03 狀態驗收。整體 exit 1，錯誤摘要 exit 4；無 T03 或發布資格。兩卡各八步另按 dev.12 實驗驗證。

## v0.2.8-dev.13

沿用 dev.12 的建置命令和變數。新增 `lab cuda plan`：只列舉 CUDA 裝置，不開 context、不跑測例；主機名稱由 Windows API 取得後只存摘要。schema 3 範圍為 `workstation`，規格 `tiny-prerequisites-v1`。Rust 依 M4/N09 編碼，Python 獨立重算且固定規格摘要。裝置以 UUID 排序並包含名稱、運算能力與 Driver API 版本，環境另列目標平台、建置版本、功能、Python 與 NumPy 版本、套件鎖摘要。它是前置子集的實驗身分，不是完整工具鏈或實體主機認證。時間、路徑及顯存餘額不進 suite_id；結果另綁原位置及檔案摘要。

```powershell
& $exe lab cuda plan
& $py -I tests/test_workstation_suite.py $exe
if ($LASTEXITCODE) { throw 'identity controls' }
$run = Join-Path $base ([guid]::NewGuid().ToString())
& $py -I -X utf8 tests/workstation_suite.py $exe $base $run
# 保存輸出的 AUDIT OK 後摘要，複驗時使用獨立保留的 $pin，不從待驗目錄取得。
& $py -I -X utf8 tests/workstation_suite.py $exe $base $run --audit $pin
```

只支援新目錄與唯讀重驗。計畫建立及重驗需兩卡可見；子程序隱藏 GPU。T00 保留 schema 1 原 ID 和兩次原始收據，T01 跑獨立 P1，T02 以同一工作站 EXE 分開比對兩組固定 FP32 參考。exit 0 僅子集通過；1 表示封存可核對但數值失敗；4 表示證據不完整或不符。不得將 `AUDIT OK` 當作數值合格。未含完整 Y12、Y03、Y11 與故障矩陣，不發 T03 資格。

Windows x64、NVCC 12.6.85、MSVC 19.44、雙 RTX 2080 Ti，固定 Tiny，工作站 EXE `895441a51bcaa90b4a1e0f9ee233c271b3182761c96245583b3d5ccab418e32a`。兩次驗檔及 P1（52 列、117 值、6 負例）通過，CPU stable 50/50，native 48/50（2052、2053 仍失敗）。反轉顯卡順序後可重驗，僅見一張卡、錯誤外部摘要、CPU-only 執行檔及移動副本均拒絕。GPU 固定八步另以 dev.12 檢查器逐卡通過。

## v0.2.8-dev.12

在 Windows x64 專案根沿用 dev.3 SDK、ref312 和固定 Tiny 三檔。`cuda` 啟用同一個 binary 的獨立實驗入口。只有明確的 `lab cuda` 前綴進入白名單；其他命令先走原 `layerferry::entry`，不會先查 GPU。只接受 `list`、`budget GPU-UUID`、`graph-eight GPU-UUID`；不接受 ordinal、注入、重試或任意模型路徑。`graph-eight` 只讀目前專案根的固定三檔，輸出包含二進位資訊，使用檢查器而非直接印出。未實作 `tiny infer --backend cuda` 或正式 `test tiny gpu`。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$env:LF_CUDA_SDK = Join-Path $base 'sdk1263'
$env:CARGO_TARGET_DIR = Join-Path $pwd 'target/gpu'
cargo test --release --frozen --no-default-features --features cuda --bin layerferry -- --include-ignored
if ($LASTEXITCODE) { throw 'workstation tests' }
cargo build --release --frozen --no-default-features --features cuda --bin layerferry
if ($LASTEXITCODE) { throw 'workstation build' }
$exe = Join-Path $env:CARGO_TARGET_DIR 'x86_64-pc-windows-msvc/release/layerferry.exe'
& $exe lab cuda list
# $suite 指向既有 schema 1 directory 清單。於獨立 PowerShell 執行雙跑。
$prior = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File tests/verify.ps1 -Suite $suite -Exe $exe
    if ($LASTEXITCODE) { throw 'verification' }
} finally { $env:CUDA_VISIBLE_DEVICES = $prior }
# $pair 指向上一命令列印的 Evidence 路徑。
& $py -I tests/check_workstation.py $exe $base $pair $suite (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'same binary check' }
```

NVCC 12.6.85、MSVC 19.44、RTX 2080 Ti 各自執行。release `03e98196b236e6665c06868699aacdae8286814106c299f744cc18e1ecfd474c`。此 SHA 綁定兩份 schema 1 驗檔、CPU FP32（隱藏 GPU，stable 50/50，native 48/50 仍失敗）及兩卡預算與八步推論。GPU 固定 42，每步 61 欄對兩模式，最大絕對差 4.917384e-7。隱藏裝置只驗證無可見卡，不是移除驅動；明確要求 CUDA 無卡時 exit 4，不回退。`test-recheck.ps1` 用 `powershell.exe -File`，避免外包裝誤傳最後一個預期撤銷子程序的 exit 4。未核發正式 T00–T03 工作站資格。

## v0.2.8-dev.11

Windows x64、WDDM、兩張 RTX 2080 Ti，release lab `5c74e3e7c2e8f04691ca38cfe0c692c9e8d5c5fd3357e8eaca1fdf47041c1132`。依 dev.3 建置；`budget` 也支援 `cuda-lab`。正式 CPU 預設不含 NVML 或 CUDA。重跑：

```powershell
& $py -I tests/test_cuda_budget.py
if ($LASTEXITCODE) { throw 'budget controls' }
& $py -I tests/check_cuda_budget.py $exe (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'budget identity or sample' }
```

用目前 CUDA context 的 PCI 位址查 System32 的 NVML，再確認 UUID 等於選定卡。每次開啟例程及每輪 graph-reload 重新取樣；NVML 缺失、查詢失敗或身分不符即拒絕。`init.free_bytes` 為兩者較小值，保留原始值在 `sample`。Arena 及工作區由低值扣除 268435456 bytes，共用同一安全餘額；不得再以 CUDA 單獨回報的記憶體遙測放寬。這是當下的預算上限，不保證未來配置成功，不能直接作大型模型容量承諾。

每卡三輪，外部 SMI 前後夾測，內部在配置前、持有與釋放後各配對一次。18 次配對視窗 19–59 微秒。兩卡 SMI 在 context 外約 1.56、2.11 GiB；在 context 內 CUDA 約 20.59、20.83 GiB，NVML 約 1.42、1.98 GiB；本次可用預算約 1.17、1.73 GiB。常駐測試的 `before`、`resident`、`after_release` 仍一律使用 Driver API，配置前的雙讀數與預算另存 `admission`。六輪皆完整寫入及驗回 16777216 bytes，NVML 都下降相同數量，釋放後回到本輪配置前。讀數不同並非 UUID 選錯，不據此斷言驅動內部成因。SMI 不是 context 內同時取樣。正式 T03 仍待工作站驗收。

## v0.2.8-dev.10

沿用 dev.3 建置及 dev.5 的 `$run/capture`（須同一版已驗矩陣）。單獨執行，不與其他測試程序並行，亦不要求關閉使用者服務。

```powershell
& $py -I tests/reference/test_cuda_reload.py
if ($LASTEXITCODE) { throw 'reload controls' }
& $py -I tests/reference/check_cuda_reload.py $exe "$run/capture" "$run/reload"
if ($LASTEXITCODE) { throw 'mixed reload' }
```

固定 Tiny、Windows x64、NVCC 12.6.85、MSVC 19.44，release lab `69ef96b07ee2d91669ae46ee4d2edeeba71113e4565b693ba7624cbf2a3cf073`、CPU `918d5e7c96de434a580f9ec8446f1a39ae8568ba47e0cf87a3e580aff9743980`。兩張 RTX 2080 Ti 逐卡 `graph-reload`，每卡同一 PID/context 重新打包、載入、卸載三輪。每輪在 dev.9 的 32 次短例中間插入一次 512 分段的 4096+128 長例，隨後是 32+8。198 次均核對獨立程序輸出、狀態及每次重設。兩卡合計 24 次成功配置、24 次顯式釋放，各 254395392 bytes（累計，非峰值）。僅統計執行緒內 Arena 的成功 Driver 呼叫，不含模組、context 或其他程序，也不把 Drop 當顯式釋放。

第一卡 Driver API 首輪卸載可用量比初始少 0.04296875 GiB，第二輪相同，第三輪再少 81920 bytes。第二卡三輪均回原值。外部 SMI 前後讀數一致，但與程序內 API 絕對值落差大，非同步採樣且原因未明，不以此核發容量或無洩漏證明。穩定 50/50、原生 48/50 保留 FAIL。正式 T03 前仍需同一工作站執行檔、新 suite_id 重驗 T00–T02。

## v0.2.8-dev.9

沿用 dev.3 的 `cuda-graph-lab` 建置，從專案根執行：

```powershell
& $py -I tests/reference/test_cuda_resident.py
if ($LASTEXITCODE) { throw 'resident controls' }
& $py -I tests/reference/check_cuda_resident.py $exe (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'resident isolation' }
```

固定 Tiny、Windows x64、NVCC 12.6.85、MSVC 19.44，release lab `cd03686f9a0a146f5b05105ef233e73be04fab62275772f696c859d47c50e8b2`，CPU `57667487264b2c0071c0d69952162837603ce80e99c40d9a53c314b2c77d8884`。兩張 RTX 2080 Ti 依序各跑 8 個新程序對照，再以 `graph-resident GPU-UUID` 在單一 PID、私有 context、單份權重和固定四個 arena 內跑 4 輪共 32 個短請求。各輪為 prompt、stop44-1、eight-retry、ple、stop46-4、one、stop44-8、bounds。每次重設兩個狀態 bank、游標、暫存與回送區；獨立核對清空摘要及與新程序相同的輸出、狀態和追蹤。請求間保留顯存供重用，結束才釋放，不是每次卸載。未開啟常駐服務或修改正式 CLI。

64 次結果相符，其中受控停止 24 次、部分提交後重試 8 次。每卡 arena 合計 42399232 bytes。每次重設後取樣，第一張可用顯存極差 0.321 GiB，末筆比首筆多 0.007 GiB；第二張不變。卸載後兩卡可用量均比末筆多 46137344 bytes，第一張未回到載入前水位。`cuMemGetInfo` 為裝置整體觀測，不能歸因單一程序，不能證明無洩漏。長例及受控停止另跑；矩陣 stable 50/50、native 48/50 仍回 1。未放行 T03。

## v0.2.8-dev.8

沿用 dev.3 的 `cuda-graph-lab` 建置和 dev.5 的工作站環境，於專案根執行：

```powershell
& $py -I tests/reference/test_cuda_stops.py
if ($LASTEXITCODE) { throw 'stop controls' }
& $py -I tests/reference/check_cuda_stops.py $exe $base (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'stop experiment' }
```

Windows x64、NVCC 12.6.85、MSVC 19.44、固定 Tiny，release lab `9466748ecccab0776aa6d4e082d5dafcf0546c73dcdc2cfac6dce80676a7c30f`、CPU `7bb24c581ae59b2d8c86f30e6aca33adfa9a546444203c6a15c0d00f320b8e7e`。兩張 RTX 2080 Ti 分開執行。每卡先以 32+8 `graph-prompt` 核對原生和穩定參考，再分別跑 `graph-stop44-{1,4,8}`、`graph-stop46-{1,4,8}`。只有這六個固定動作在完整投影後、一般 GPU greedy 前，把 248044 或 248046 的單一分數設為 1000000。未改權重或直接塞入生成 ID。檢查器只允許追蹤中這一個 FP32 值不同；檢查已提交狀態、最後實際輸入、回送次數、停止原因與位置。第 8 步停止優先於上限。12 次停止，2 次正常到達上限。非自然 EOS，亦不驗跨請求殘留。dev.7 矩陣重跑 stable 50/50，native 48/50 仍失敗。

## v0.2.8-dev.7

沿用 dev.5 擷取及檢查命令，另先跑 `& $py -I tests/reference/test_cuda_chunks.py`、dev.3 的 Rust 測試（含 `span_atomicity`）。本版每卡十項；增加 `graph-chunk127`、`graph-chunk512`，須新擷取。固定 Tiny，Windows x64、NVCC 12.6.85、MSVC 19.44，release lab `41f0c4fa02bedbfe961633c4637e26d6692c20ce679e689b88cf16a1a1559865`，CPU `ae49143eb92822e6b6de3c6769f7332ee5963505b64e85c69cf81fcb20c37d39`。

預填每段僅在起點複製一次 live，逐列以絕對位置更新 private；八層算完才計入完成列數，長度、起點、完成數、上限與 guard 通過後一次換 bank。段內取樣為尚未提交的狀態，取樣時另查 live 未改。生成時恢復逐列提交。兩張 RTX 2080 Ti 分別驗證 4096+128：逐列 4096 次提交，127 列共 33 次（最後 32 列），512 列共 8 次。兩卡三種切法及逐列重試的 128 個 ID、分數、20 點追蹤及狀態摘要一致。stable 50/50，native 48/50，檢查器仍回 1。這不是一次並行計算一整段，不代表吞吐改善；未注入段內程序崩潰。

## v0.2.8-dev.6

沿用下節環境與重跑命令，先跑 `& $py -I tests/reference/test_cuda_pair.py`。新版擷取器要求每卡八項，正常與重試都跑，故舊 dev.5 擷取不適用。16 份結果中四份為 4096+128 長例。兩張 RTX 2080 Ti 各自配對，固定 Tiny、Windows x64、NVCC 12.6.85、MSVC 19.44，release lab `013dac55c744683632cdb7fb545abc435afb182545faab6cfcb14d76a7d6f89e`、CPU `363fe618efa07ac7fca68fd13f930a88773badd8fbfbbd6f97d7041e27286696`。

第 65 個生成步（位置 4159）保留輸入、已提交狀態、私有分支與重跑前後的摘要。重試先跑四層，要求私有狀態已改變、提交因層數不全遭拒，游標與已提交狀態不動，重新載入後與正常組同起點。八層完成後比對同卡提交摘要、全部 128 個 ID 與分數、20 點追蹤及狀態摘要。兩對一致，跨卡亦一致。這是同程序內拒絕部分提交，不涵蓋斷電、程序崩潰或重啟。重複對照不增加獨立參考數；穩定 50/50、原生 48/50，矩陣比較器仍回 1。

## v0.2.8-dev.5

使用 dev.3 的專案根、`cuda-graph-lab` 建置與 `$exe`、`$base`、`$py`。沿用 dev.4 的參考工作站，不下載模型。分開留存擷取與原生／穩定比較；比較器任一模式失敗都以非零退出，先讀新報告，不能由上層程序改判通過。

```powershell
$run = Join-Path $base ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
& $py -I tests/reference/test_cuda_matrix.py
if ($LASTEXITCODE) { throw 'matrix controls' }
& $py -I tests/reference/run_cuda_matrix.py $exe "$run/capture"
if ($LASTEXITCODE) { throw 'capture failed' }
& $py -I tests/reference/check_cuda_matrix.py $exe $base "$run/capture" "$run/matrix"
if ($LASTEXITCODE) { throw "check $run/matrix/report.json; retain both selectors" }
```

Tiny 固定三檔、Windows x64、NVCC 12.6.85、MSVC 19.44，兩張 RTX 2080 Ti 依 UUID 分開執行。release lab `aaf49deef675cbe106d3ed6331f239957cb08d6806dd0820d313993cda48c715`，graph cubin `8c88fd2e8542d84f7eb6e0bec57508e0ede68403178bdab3fda61631b2f3e011`。每卡七種固定排程。prompt 由 Rust 選單提供，後續 ID 僅由裝置回送；不提供任意輸入。長例重用同一個 4096 前綴的中途結果，驗 20 個完整追蹤點，另核 128 個生成 ID 和分數；最後輸出 77697 不再送回，故處理到 4223。第二卡在零起位置 4159 的第四層後拒絕部分提交再重試。兩卡的對應追蹤、生成與狀態摘要相同，檢查器對相同內容只比對一次。兩卡長例各十個可用顯存樣本未下降，非多請求洩漏或效能驗收。

穩定 50/50，最大絕對差 7.748604e-7，logits 9.313226e-8。原生 48/50，2052、2053 為 FAIL，與 CPU `bd2df46b88d3f8a629bb2d34accd707b3c007ccc5379dd733a24e37c08cae8f6` 的 78 個失敗欄位及其首差索引相同，未調整容差。50 指參考檔，不等於獨立請求數。分隔符及停止 ID 作為輸入不等於實際生成停止。未核發正式 T03、T04 或發布。

## v0.2.8-dev.4

沿用下節的 `cuda-graph-lab`、`$base`、`$py`、`$exe`，同一工作站須保有 dev.3 的獨立驗收收據及兩組固定長參考。從專案根以新的外部路徑執行：

```powershell
& $py -I tests/reference/test_cuda_decode.py
if ($LASTEXITCODE) { throw 'decode controls' }
& $py -I tests/reference/check_cuda_decode.py $exe $base (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'eight-step mismatch' }
```

`graph-eight` 與 `graph-eight-retry` 只接受裝置 UUID。Seed 42 上傳一次，後續以 D2D 把 GPU argmax 的四個 bytes 送回 Embedding 與 PLE。Rust 只排程、驗 ID、處理停止條件及診斷；生成 ID 與已消費 ID 分開。位置由已提交游標取得，QSA 追加當前位置並每四列建組；PLE 保留兩個 ID 和九列卷積輸入；GDN 繼承裝置端記憶。重試版在前四步已提交後，於第五步完成四層時拒絕部分提交，驗證先前狀態與輸入未變才重跑。全量複製與逐站回讀是診斷設計，不用來估算速度。

固定 Tiny、Windows x64、NVCC 12.6.85、MSVC 19.44，兩張 RTX 2080 Ti 分開跑。release lab `32df7a82cef187c2761d34753c035e1ec1fdc12b409f67c9789dc1ec167024ba`，graph cubin `8c88fd2e8542d84f7eb6e0bec57508e0ede68403178bdab3fda61631b2f3e011`。四次輸出均為 `14510 147909 106987 195814 183478 130744 195814 216620`；原生與穩定每步都驗 61 欄、完整詞彙分數及 ID。首次直接比對在第八步遇到 QSA 排序不同；依 CPU `compare.py` 只整理上游排名成時間順序，候選不得排序或去重。報告保留 `ranked_order_differences`，第 3、7 層索引同集合但先後不同。最大絕對差 4.917384e-7，logits 4.842878e-8。驗證每步狀態摘要跨卡及重試相同，不表示已逐元素比對所有快取。兩個停止 ID 僅有單元控制，這批實際到達八步上限。非長序列、雙卡協同、發布或速度驗收。

## v0.2.8-dev.3

本版已另行核准隔離八層實驗，限固定 Tiny、單卡單步、兩卡依序測試。下方各版未核准狀態是歷史；`workspace.json` 的 `graph=false` 是原工作區範圍，不將它改寫成整圖許可。正式 T03、發布、連續生成和雙卡協作均未驗收。

從專案根啟動。沿用 dev.2.1 工作站、v0.2.4 的 SDK，固定三檔留在 `models/Tiny-Qwen4`。獨立參考與舊驗收收據只由檢查器讀取。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$py = "$base/ref312/Scripts/python.exe"
$env:LF_CUDA_SDK = Join-Path $base 'sdk1263'
$env:CARGO_TARGET_DIR = Join-Path $pwd 'target/gpu'
cargo test --release --frozen --no-default-features --features cuda-graph-lab --example cuda_lab -- --include-ignored
if ($LASTEXITCODE) { throw 'graph tests' }
cargo build --release --frozen --no-default-features --features cuda-graph-lab --example cuda_lab
if ($LASTEXITCODE) { throw 'build failed' }
$exe = Join-Path $env:CARGO_TARGET_DIR 'x86_64-pc-windows-msvc/release/examples/cuda_lab.exe'
& $py -I tests/reference/test_cuda_graph.py
if ($LASTEXITCODE) { throw 'comparison controls' }
& $py -I tests/reference/check_cuda_graph.py $exe $base (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'graph mismatch' }
```

`graph-one GPU-UUID` 與 `graph-retry GPU-UUID` 回傳二進位 FP32 追蹤和結尾 JSON，不直接印至主控台。Rust 核對固定檔案與打包摘要，僅載入權重，CPU 不做模型算子。獨立 `graph.cubin` 用裝置端的當前 HC 輸出取代單站公式輸入，串接 Embedding、六個 GDN、兩個 QSA、八個 MoE、PLE、殘差、最終 HC、全詞彙投影與 GPU 選詞。主機讀回中間值作診斷，不回填下一層。第 0 層不檢查尚未寫入的 PLE 欄，從第 1 層起檢查。重試在前四層後拒絕部分提交，核對舊狀態未變後重新從冷狀態執行。

Windows x64，NVCC 12.6.85、MSVC 19.44，兩張 RTX 2080 Ti 逐卡各正常和重試一次。release example `f9da513e89f4e5950096a0133b998331fd4627eff83278e73215fea64d32d63c`，graph cubin `7dd88055bde7bb7f8c516c32f94914c6593ec26125acb657e96d94f6c577c666`。四次皆 `42 → 14510`，61 欄最大絕對差 1.266599e-7，248,320 個 logits 最大絕對差 2.235175e-8。原生和穩定的單步參考檔相同，不重複計覆蓋。完整追蹤及狀態摘要跨卡與重試一致；沒有獨立驗證每一個狀態位元組的數值。這是單步冷啟動，QSA 僅一列，PLE 無歷史。CPU `71df112e8c23b4fcf643e2aa18dcf5c960eef87be7e8c38e81c4a5b9395dca99` 長例原生仍 48/50，穩定 50/50。沒有宣告 GPU 長序列正確或加速倍率。

## v0.2.8-dev.2.1

沿用 dev.2 的工作區與建置步驟，在 `check_cuda_workspace.py` 前追加：

```powershell
& $py -I tests/check_cuda_handoff.py $exe "$base/close-v0133-01/refs/stable/a/stable/one-0.npz" "$job/handoff"
if ($LASTEXITCODE) { throw 'handoff failed' }
```

`handoff GPU-UUID` 只接受固定 token 42 的八個 32 維 FP32 參考殘差。一次上傳至借用的 GDN 暫存，按序做裝置內拷貝，交替用 A/B 兩個殘差槽，讀回驗證後另存於私有狀態各槽首 128 bytes 作標記。其餘資料歸零。八個位置各自模擬中止，包含最後一層完成但尚未提交；另在第 5 次交接故意複製第 1 組，拒絕後重試，只有完整一輪交換狀態。非推論、非真實 KV/GDN 更新、非跨卡傳輸。禁止將此固定輸入接進整圖候選。

Windows x64、兩張 RTX 2080 Ti 各跑一次。GPU `2ab586b668541732acd0f340ad26f4439d8503e54243e5f23f3009782ffd684e`、CPU `ba6fa893ccfffcd3e7033d8f96b27eb0c5d1ae690d7f8ffd70c26126fef5efd0`。兩卡交接摘要相同；主機重算每個中斷點的全部狀態位元組摘要。workspace 只比對運輸與各站基準，不核發整圖資格。CPU 原生 48/50、穩定 50/50，無新增差異。

## v0.2.8-dev.2

`workspace GPU-UUID` 用固定位元組模式，不讀模型、不跑推論。兩個狀態區各 14,294,784 bytes，分別容納六層 GDN、兩層 4,224 列 QSA、PLE；工作區 1,226,752 bytes，供殘差、隱藏值、三種算子暫存和單列 logits。實際請求合計 29,816,320 bytes，不含權重、驅動、配置取整、cuBLAS、主機或其他程序；另保留 256 MiB 入場餘額。每段資料 256-byte 對齊，哨兵覆蓋所有間隙及尾端；不能把原始長度直接加 256 當作尾端需求。

每輪透過裝置對裝置拷貝建立私有副本。模擬只寫四層、破壞尾端 padding、以過期游標提交；拒絕後核對已提交資料摘要。重試從原件複製，成功交換狀態區，另驗覆寫暫存不影響兩個副本。這是合成故障注入，不是 CUDA 驅動中斷復原。現有各站仍使用自己的實驗緩衝區。

使用下節及 v0.2.4 的建置方式。須保留 v0.1.34 confirmed 收據及 v0.2.8-dev.1 `v028-954129c9` 的七份固定報告。在新外部 `$job` 下以同版建置重跑五個 GPU 比較器至 `ops`、`gdn`、`qsa`、`moe`、`final`，以及兩次 CPU `compare.py` 至 `native.json`、`stable.json`。原生仍應 exit 1、穩定 exit 0；無報告或非預期差異均停止。`$exe` 指 GPU example，`$cpu` 指 CPU release CLI。

```powershell
& $py -I tests/test_cuda_workspace.py
if ($LASTEXITCODE) { throw 'policy checks' }
& $py -I tests/check_cuda_workspace.py $exe $cpu $job
if ($LASTEXITCODE) { throw 'workspace blocked' }
```

Windows x64、兩張 RTX 2080 Ti 逐卡各兩次；NVCC 12.6.85、MSVC 19.44。GPU `5cddf6c5382b787a4e47271dbabc3075ed6565164dff97a4cdbd9db000415407`，CPU `2fcb4f0bd0a40253cfedf4d196dcadcf84cfbe5f129b76ba5295227f0ad7dd93`。Python 獨立重算完整配置及填充值摘要，核對新舊七份報告（只替換已驗證的執行檔摘要與 GPU 版本欄），前後重查。原生差異未豁免。

**下一關，尚未授權。** 工作區 PASS 只供審查。擴大範圍須另訂獨立整圖實驗，不能改寫 `workspace.json` 或既有准入憑證。限固定 Tiny、單卡逐一、獨立 opt-in example；先從單 Token 八層驗證開始，禁止凍結參考值注入層間、禁止靜默 CPU 回退。逐層比對殘差、路由、選列和完整 logits；故障須保留前一次提交。連續生成、正式 T03、發布和效能分開驗收。

## v0.2.8-dev.1

沿用 v0.2.4 的 Windows x64、NVCC 12.6.85、MSVC 19.44、`cuda-ops` release 建置和 `$base`、`$exe`。須有固定 Tiny 權重、`v0113-hc-01/hc-ref`、`v0115-ple-01/ple-ref` 和 `v0116-head-01/head-ref`；測試器先核對三份獨立參考摘要、各附件和模型，僅將固定輸入和權重送至候選。無須另行下載模型。

```powershell
$py = "$base/ref312/Scripts/python.exe"
& $py -I tests/reference/test_cuda_edges.py
if ($LASTEXITCODE) { throw 'edge controls' }
& $py -I tests/reference/check_cuda_edges.py $exe $base (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'edge comparison' }
```

`edges GPU-UUID` 僅接受管線傳入 1 或 10 的 PLE 切段值與釘選的 8,024,928 bytes。Embedding 核對 10 個 ID 的四路廣播；HC 17 站各九列，16 個殘差站含注入與加回；PLE 兩組獨立十列序列，分隔重設 ID 歷史但保留卷積歷史。最終混合器用凍結的 32 維輸入，裝置內接獨立 BF16 LM Head，逐列檢查完整詞彙及 GPU argmax，零向量同分取最小 ID。輸出為 14,944 個 FP32 觀測值、九列全詞彙分數和結案 JSON，無收據不得採信。

兩張 RTX 2080 Ti 分開實測，兩種切段共四組，完整輸出摘要一致。Embedding、ID 視窗、PLE 列與原始位元精確；浮點容差沿用 `1e-5 + 1e-5 × abs(ref)`，最大絕對差 2.384186e-7，單輪核對 2,234,880 個詞彙分數。release example `13e5f109137637d65f523e7f69d3cb2c99193d5005efb9d905e4501e98fc82e5`，cubin `9cac4cd89a772e9d232ac79e17b6e794609c9cbca8acf22d484dc77c0283192e`，CPU CLI `47127ef88d2200f00a31eeac052a95b0b2045ebc0cd1cdac2a9ba1a9932354e8`。CPU 穩定 50/50、原生 48/50；除執行檔摘要外與 v0.1.34 各自完全相符。

**整圖缺口**：目前不同站各有固定測試 ABI。GDN、QSA 尚使用公式輸入，MoE 使用凍結列，HC/PLE 不接收上游裝置即時輸出。不可把各站串列執行視為整圖。v0.1.34 `isolated-device-primitives-only` 不授權整圖。若要擴大隔離範圍，需另訂入場規則、固定工作區與共享狀態、故障回滾、八層及最終分數比對；正式 T03 仍須依第 07 章重驗。

## v0.2.7

沿用 v0.2.4 的 Windows x64、NVCC 12.6.85、MSVC 19.44、`cuda-ops` release 建置及 `$base`、`$exe` 變數。須有 Tiny 固定模型與獨立 Y07 參考目錄（`reference.json` SHA-256 `21648b1fe48f98e5c866c6c89b05626028aa3fe5b7e93fe8d373c6360f3e8e63`）。

```powershell
$py = "$base/ref312/Scripts/python.exe"
& $py -I tests/reference/test_cuda_moe.py
if ($LASTEXITCODE) { throw 'MoE controls' }
& $py -I tests/reference/check_cuda_moe.py $exe "$base/v0114-moe-01/moe-ref" (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'MoE comparison' }
```

每層 73 列：4 個上游觀測輸入、4 個已封存公式輸入、64 個正反路由方向和 1 個全零同分輸入。比較前先用固定 BF16 權重獨立計算 FP32；FP64 複核沿用參考端的離散選擇。`moe GPU-UUID` 管線按層核對權重與輸入摘要，僅接受 7 或 73 列批量。CUDA 以八道累加、共用倒數計算 softmax，指數使用 double exp 後轉 FP32，機率同分以小 ID 優先。第九名是邊界觀測，實際只計算八個路由專家與另一個共享專家。顯式重測位置 2187、M=4151 的邊界和非有限拒絕。

逐欄核對 15 欄，專家 ID 精確，其餘對參考沿用原容差；另依候選各站回傳值精確重算 FP32 加權與共享合併，防止微小重複貢獻被容差掩蓋。兩張 RTX 2080 Ti 逐卡、兩種批量，共 32 組，584 個不同層列組合。最大絕對差 5.960465e-8。例程 `f63a5c2f8616de59a0266068efd673c8a90dc0f17cb994522fa9b422782bbddc`，cubin `e55542d2416058bc3641ddeb63a6ac01126d775c91939c8557451a7ef0f3a8b4`。CPU `e46ba4c24820240bbd80e770e5b57da8940ba07ff1ae3a22a9610941e6d57e07` 穩定 50/50、原生 48/50，除 exe 外與 v0.1.34 各自報告相符。不是整圖、跨卡調度、效能或正式發布驗收。

## v0.2.6

沿用 v0.2.4 的 Windows x64、NVCC 12.6.85、MSVC 19.44、`cuda-ops` release 建置及 `$base`、`$exe` 變數。備妥固定 Tiny 三檔，從專案根執行：

```powershell
$py = "$base/ref312/Scripts/python.exe"
& $py -I tests/reference/test_cuda_qsa.py
if ($LASTEXITCODE) { throw 'QSA controls' }
& $py -I tests/reference/check_cuda_qsa.py $exe (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'QSA comparison' }
```

`qsa GPU-UUID` 是診斷管線。僅接受第 3、7 層釘選權重（兩個 little-endian u32 指定層與批量，後接 128512 bytes FP32）。CUDA 產生固定公式輸入，逐批寫入 4224 列 K/V 和原始索引鍵；完成四列才取時序平均、正規化並在組首位置旋轉。這是固定容量診斷快取，未做淘汰或外移。批量 17 在各查詢點停下，批量 512 容許預填未來列；兩者都只能按當下前綴選擇完整組，保留未滿組的尾列。短前綴額外計算分數僅供對照。長前綴取前 512 組，同分依小組號，最後恢復時間順序。以兩個 KV 頭服務 16 個查詢頭，計算 softmax、加權、門控及投影。排名採直接兩兩比較，目標為正確性，不是效能基準。

每組回傳 22 個查詢點的固定大小追蹤、完整最終快取及結案 JSON。NumPy `qsa_ref.py` 獨立重建，選列精確，其餘沿用 `1e-5 + 1e-5 × abs(ref)`；同層跨卡和切段摘要須相同。GPU 負控包含正負零、相鄰 FP32 分數、非有限拒絕。測試另驗封包損壞、快取破壞、截短與未來列。

兩張 RTX 2080 Ti 逐卡驗證，共 8 組、176 次前綴對照，最大絕對差 9.536744e-7，選列無差異。release example `23dc2b026b630d02d2ca1a9cd52c36eb28d7065f1c13a0d5aa1540cecc8cf2e6`，cubin `96de135ded721a4f21028b1c7db7cec39476ceae5564e18080369797f65d9242`。CPU CLI `e2d974d02f1ac6d863dcc1a33e82f4a35fabf3b513d62222eaf6d86222ccbfec` 兩組整圖比較與 v0.1.34 基準除 exe 外相同；原生相容性仍失敗。這不是 4224 步完整解碼、正式 GPU 推論或雙卡協同。

## v0.2.5

沿用下節環境和 `cuda-ops` 建置命令，`ops.cu` 包含 `gdn.cu`。在兩張 RTX 2080 Ti、sm_75、NVCC 12.6.85 和 MSVC 19.44 上逐卡驗證。固定 Tiny 三檔備妥後，在下節已定義 `$base`、`$exe` 的同一工作階段執行：

```powershell
$py = "$base/ref312/Scripts/python.exe"
& $py -I tests/reference/test_cuda_gdn.py
if ($LASTEXITCODE) { throw 'GDN controls' }
& $py -I tests/reference/check_cuda_gdn.py $exe (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'GDN comparison' }
```

`gdn GPU-UUID` 只供上述測試器透過管線使用。輸入為三個 little-endian u32（層、列數、切段）與固定順序的 10,416 個 FP32 權重，按層鎖定 SHA-256。Python 核對原始 BF16 模型，獨立產生 NumPy FP32 參考，前十列另核 FP64。GPU 自行產生公式輸入，單一 256 執行緒區塊執行投影、四點因果卷積、正規化、衰減、更新、門控和輸出投影。相鄰 V 頭共享 Q/K，裝置端保持三列歷史與八個 32×32 記憶矩陣。每次呼叫後讀回驗證，主機不回填狀態。

輸出為每列 13,376 個 little-endian FP32，依 `gdn_ref.py` 的 22 欄順序，最後附 JSON。缺少成功結案或任一列失配即拒絕整批。此實驗會傳回中間張量，非吞吐量基準。第 0 層 4,224 列，1、2、4、5、6 層各 39 列，均比較 17 與 128 兩種切段。逐元素容差不變，輸入和選頭精確，跨卡與切段要求同層完整摘要相同。驗收程式另測抹除歷史或記憶、錯頭、截短、非有限值。

實測 release example `c3f4c3caf9b7f479ba021602f21f1128b684df65aca12888f4f374fad07dc0b2`，24 組最大絕對差 1.192093e-7。CPU CLI `7607e351ab2ae596f596fb3900157cebb751cc4d356c993e505534cc09542efa` 穩定 50/50，原生 48/50 與 v0.1.34 的比較內容一致。各層獨立，並非六層串接、真實 prompt、完整 GPU 推論、雙卡協作或正式放行。

## v0.2.4

2026-12-23，Windows x64、兩張 RTX 2080 Ti，各卡分開跑兩次。使用獨立 `cuda-ops` example，不接入 CPU 推論、無 PTX 回退，不改 T03 或原生相容性結論。此版明確要求的隔離算子實驗不使用模型、cuBLAS 或 PyTorch。NVCC 12.6.85 用本機可攜 MSVC 19.44.35229，這不是正式 T03 的 MSVC 193x 基線。

在專案外的空白 `sdk1263` 目錄，按 NVIDIA [12.6.3 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.6.3.json) 核對 windows-x86_64 的 cuda_nvcc、cuda_cudart、cuda_cccl 三份 ZIP SHA-256 後，分別用 Windows 內建 `tar.exe -xf <zip> --strip-components=1` 解到同一目錄。保留授權檔，不修改全域 PATH。僅限本機 `.local/toolchain/msvc` 缺少標準腳本時，用 `tools/portable-vcvarsall.bat` 補到其 `VC/Auxiliary/Build/vcvarsall.bat`，禁止覆寫現有安裝。實際環境由 activate.ps1 提供。預設 CPU 及原有 cuda-lab 不需 SDK。

```powershell
. ./.local/activate.ps1
$base = Join-Path $env:LOCALAPPDATA 'LayerFerry'
$env:LF_CUDA_SDK = Join-Path $base 'sdk1263'
$env:CARGO_TARGET_DIR = Join-Path $pwd 'target/gpu'
cargo test --release --frozen --no-default-features --features cuda-ops --example cuda_lab
if ($LASTEXITCODE) { throw 'test failed' }
cargo build --release --frozen --no-default-features --features cuda-ops --example cuda_lab
if ($LASTEXITCODE) { throw 'build failed' }
$exe = Join-Path $env:CARGO_TARGET_DIR 'x86_64-pc-windows-msvc/release/examples/cuda_lab.exe'
& "$base/ref312/Scripts/python.exe" -I tests/check_cuda_ops.py $exe (Join-Path $base ([guid]::NewGuid().ToString()))
if ($LASTEXITCODE) { throw 'operator comparison failed' }
```

`ops GPU-UUID` 使用嵌入的 `sm_75` cubin。七列固定輸入，RMSNorm 用有效 gamma、epsilon 1e-6、寬 8/32/64/128，另測平方和溢位與鄰列隔離；SiLU 寬 257 含 ±100；RoPE 寬 64/128，主機傳入角度，裝置計算三角函數並旋轉前 16 維，其餘逐位元檢查。與 Rust 純量參考逐元素比對 `1e-5 + 1e-5 × abs(ref)`，不接受非有限正常輸出。不是完整權重轉換、GPU 角度生成或融合測試。

實測 release example `0e713a9424094f987e29a58741667e57f14112981d562c66f1161fd81b9ec3d4`，cubin `9ed7380f4fb258983fdc979e3eaae750a8a714aa482f64f4644655274101946f`。每輪 4,767 值，四輪結果摘要一致，最大絕對差 4.768372e-7。CPU Tiny 固定三檔重測兩組整圖；與 v0.1.34 比只變更 exe 摘要，穩定 50/50、原生 48/50。

## v0.2.0–0.2.3

以 v0.1.34 `8a6539a` 的 [CPU 實驗基準](tiny-cpu.md#v0134-cpu-實驗基準) 為前置，正式 T03 和發布仍未通過。該版驗收工具釘住 0.1.34，重跑請用對應 checkout。這裡只用固定合成資料，不載入模型。`cuda-lab` 僅供獨立 example，預設依賴樹沒有 cudarc。不是正式 `cuda` 後端。

Windows x64、CUDA Driver API 版本至少 12060、sm_75、cudarc 0.19.8 動態載入。使用 System32 驅動。只有 gemm 需要 `%LOCALAPPDATA%/LayerFerry/ref312/Lib/site-packages/torch/lib/` 內已核對 Y12 離線 wheel 的 `cublasLt64_12.dll`、`cublas64_12.dll`。兩份檔案均按 `src/cuda/gemm.rs` 的雜湊檢查；不執行 Python 或 PyTorch，不配送 DLL。尚未建立可攜 GPU 套件，也未驗 nvcc。

```powershell
. ./.local/activate.ps1
$env:CARGO_TARGET_DIR = Join-Path $pwd 'target/gpu'
cargo test --release --frozen --no-default-features --features cuda-lab --example cuda_lab
if ($LASTEXITCODE) { throw 'lab tests' }
cargo build --release --frozen --no-default-features --features cuda-lab --example cuda_lab
if ($LASTEXITCODE) { throw 'lab build' }
$exe = './target/gpu/x86_64-pc-windows-msvc/release/examples/cuda_lab.exe'
$inventory = & $exe list | ConvertFrom-Json
if ($LASTEXITCODE -or !$inventory.devices) { throw 'inventory' }
foreach ($gpu in $inventory.devices) {
  foreach ($action in 'init','memory','transfer','gemm','gemm') {
    & $exe $action $gpu.id
    if ($LASTEXITCODE) { throw $action }
  }
}
```

- 0.2.0：只接受完整 UUID。逐程序建立私有 context，成功必須明確釋放。無效 ordinal 或操作回 4。
- 0.2.1：16 MiB 單一 arena，256 byte 對齊。64 輪切片與重設，驗剛好和多一 byte。不是 64 次驅動配置，不包含驅動或 cuBLAS 內部工作區。
- 0.2.2：同步 HtoD / DtoH，7 種長度每方向 5,247,746 bytes，短一 byte 拒絕，逐 byte 比對。
- 0.2.3：cuBLAS SGEMM，列主序以轉置等式送入，M/K/N 分別 2/3/2、17/13/11、128/256/64；Rust 純量 CPU 獨立重算。非有限和截短拒絕，容差 `1e-5 + 1e-5 × abs(ref)`。

2026-12-23 Windows x64，兩張 RTX 2080 Ti 約各 22 GiB，driver API 13030、cuBLAS 120604，release example SHA-256 `f30e6f14492b71422ac5ccbe3169a15c3755e06c95034d9fcb980cb4600fd78a`。逐卡各跑兩輪矩陣，12 次共 33,532 個輸出，最大絕對差 0，各形狀四次摘要一致。輸入刻意選可精確表示的二進位分數；不代表任意 FP32 或模型一致，也未測吞吐量、雙卡傳輸或協同推論。