# LayerFerry 開發紀錄

- dev.48.4 [完整選列與封存隔離](docs/cuda-lab.md#v028-dev484) 的外部驗證根為 `%LOCALAPPDATA%/LayerFerry/series-review484/`，工作站規格 v36。早版證據僅供比較，不同 EXE 拒絕沿用。

- dev.48.3 [Z07 實測差異與 T09 跨批判定](docs/cuda-lab.md#v028-dev483) 的外部驗證根為 `%LOCALAPPDATA%/LayerFerry/series-review483/`。同建置完整工作站回執與針對 Z07 的控制須分開，不得把引入的差異當成真實模型回歸或提升正式資格。

- dev.48.2 [證據聯驗與拒絕對照](docs/tiny-cpu.md#v028-dev482) 使用工作站規格 v34，外部驗證根為 `%LOCALAPPDATA%/LayerFerry/series-review482/`；以該建置完成的回執為準，舊批僅作對照。未修改預設推論、獨立參考或正式放行條件。

- dev.48.1 [驗證工具防護](docs/tiny-cpu.md#v028-dev481) 的新建置、測試、來源快照及報告索引保存在 `%LOCALAPPDATA%/LayerFerry/series-qsa-precommit48/`；dev.48 舊批保留原摘要，不承接為新建置成績。

- dev.46–48 [原生 QSA 聯驗](docs/tiny-cpu.md#v028-dev48)：Windows x64、固定 Tiny 三檔、FP32 及路由專家 down Q8。工作根 `%LOCALAPPDATA%/LayerFerry/series-qsa-b91d1a`，有效來源快照 `46.zip`、`47.zip`、`48-final.zip`（初稿 `48.zip` 沒有最終聯驗清單修正）。各版十組一般 CLI 與 dev.45 相同，兩張 RTX 2080 Ti 逐卡八步與基線相同，非雙卡協同或正式 T03。實驗使用 opt-in `cpu-window-msvc-v1`，未修改原生或穩定參考，未放寬容差。
  - dev.46 `trace46-03/qsa-trace.json` `4fdf140f5b2cb10ee93f84f95151b7f61b94e361c2c07585255abf14219b00df`。原生各精度 4,358 列，兩者各 239 列只改遮罩寬度即換組。工作站 `d14-044222/v46/summary.json` `4f2728a321b022fbfd5ca77c9a9e43730511b9302845c095e9b950ce76fc1805`。
  - dev.47 `replay47.json` `146674f022774294334ade9bb677abcebf69e72c6984d1b349da13b9c2475b38`。17,432 封存重放、1,632 合成列、七個拒絕對照。工作站 `d14-044222/v47/summary.json` `11a43d8429c9b300a92aef61e0784a212ad631f2bc284a3b68751d89a8a0c431`。兩版各重驗 1,207 檔、12 共同報告一致、31 PASS／4 FAIL／1 BLOCKED。
  - dev.48 `48-final` EXE `ed807ce9db660770ac4ec4ec2be47243a17ccf8e7df6ca21f569d9f7c8d6f419`，`window48-final/experimental.json` `783fd05448cf2793517728bf9478af4d91cac7a9c80828fcb96cca8a72c2c113`。原生實驗 FP32 50/50、Q8 261/261、尾鍵 12/12、取消 6/6；第 2,052 列兩條 Y03 路線各自吻合但所選組不同，並未修復上游跨分段資格。
  - dev.48 最終工作站 `d14-044222/v48-final/summary.json` `089001e359ea38ef9ee09fba98877bebb29d88284e916ba34ac1fa18f455aac8`，1,207 證據檔及 12 共同報告重驗，31 PASS／4 FAIL／1 BLOCKED。`series-qsa-b91d1a/v48-final-joint.json` `af4f7dcc2cc35e1a357e86d5aa1abfb49037d468d1a35118e5d3faccd8eb77e0`，同建置兩份證據讀回，已知原生問題退出 1，錯摘要退出 4；正式 T03／發布仍為 false。

- dev.43–45 [工作站](docs/cuda-lab.md#v028-dev45)：基準 `674e5a4`。Windows x64、Tiny 三檔、兩張 RTX 2080 Ti 各自八步。快照 `%LOCALAPPDATA%/LayerFerry/series-674e5a4/{43,44,45}.zip`，同名目錄另留 EXE。三版各十組 CLI、十二份共同數值報告（排除已核對的 EXE 身分）與 dev.42 相同。各批 1,207 檔重驗；31 PASS、4 FAIL（y03-native、native、y11-long、native-tail）、1 BLOCKED（rust-y03-native）。dev.45 完整重跑同結果，無 FLAKY，首個失敗仍指向第一批。exit 1，非正式 T03。下列外部摘要位於 `%LOCALAPPDATA%/LayerFerry/d14-044222/<批次>/summary.json`。
  - v43 `5e965f8e24a0ac76b9bd5585e1817a49df59c4d7a96ca87dda186803e57faa3c`，EXE `7a96829b7911817c9948e4106e9881556f5e917f0df53de930d2bbcbf5974ca8`。
  - v44 `f03c3ca9403fcd7851ceb08667f049af4e180b2b78945d9f769caabd7eb92763`，EXE `a8032b3a7cc9ed22bb5f3a2cb597ff01571df7e483a2bf7036efcb5ee7bfb3a2`。
  - v45 `43d8cbcf6ef91e96ecbe9d1db93a4d712740621c27259ba079cac724bac011c6`，EXE `50d90bfd2f18d377d1e8e462b01a881321cc1ed0ed18702c98ac94c5764b291b`。
  - v45-retry `ef34822b50dcd3ad0a2284ed659aca257cd9de0103b9d3c84b136ad51daed0db`，同一 EXE。`series-674e5a4/v45-retry-t09.json` SHA-256 `cf6f3c0381471ecf992fafe075a2d228f1a03ba9f32bfd9992b0180cd7e0d0dd`。

- dev.40–42 [工作站](docs/cuda-lab.md#v028-dev42)：Windows x64、Tiny 固定三檔，雙 RTX 2080 Ti 另跑逐卡八步。快照 `%LOCALAPPDATA%/LayerFerry/series-21639b6/{40,41,42}.zip`，各版目錄另留 EXE。48 個專家運算故障與 PLE、半寫中斷及新目錄復原通過。尾鍵六次取消、七個拒絕、穩定 12/12；原生 2052 層 3、7 選列不符，層 7 壓縮鍵最大差 0.0005501508712768555。三版各十組 CLI 與十二份共同數值報告（另核 EXE）與 dev.39 相同。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261。重驗均 exit 1，不核發 T02/T03。
  - dev.40 `%LOCALAPPDATA%/LayerFerry/d14-044222/v40/summary.json` SHA-256 `6fb6b8d2727b28f33d90503a986f7ab287ec6a373b09bba16175dd6ca61772bc`，EXE `464bcff03681ed9ea2302f7dd2abe43dcadff15849c9a5530ee24a918597f385`。
  - dev.41 `%LOCALAPPDATA%/LayerFerry/d14-044222/v41/summary.json` SHA-256 `5db7ec61e813e047a9aaa7aacf197cf4cce9c41fa373db5cb3d66b3959757143`，EXE `850863b1ae6435f149a196a2030c13b222e9096b829c8bff5e698a0e0b0bebd3`。
  - dev.42 `%LOCALAPPDATA%/LayerFerry/d14-044222/v42/summary.json` SHA-256 `4128a92447093bcd177700968f475d3e47ff37a5cea2b5be503bba4c5b33fab6`，EXE `c94f0bba46c43f8561634bab8286ee2b34b26a75f2ffc03c2b117d3dbae15f1a`。

- dev.37–39 [工作站](docs/cuda-lab.md#v028-dev39)：Windows x64、Tiny 固定三檔，雙 RTX 2080 Ti 另跑逐卡八步。快照 `%LOCALAPPDATA%/LayerFerry/series-320ad29/{37,38,39}.zip`，各版目錄另留 EXE。7 錯檔、53 視圖比較器負控、4308 列 LM Head 重算通過。三版各十組 CLI 與 dev.36 相同，十二份共同數值報告另核 EXE 後與 dev.24 相同。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261；原生 Y03 長例受阻。重驗均 exit 1，不核發 T02/T03。
  - dev.37 `%LOCALAPPDATA%/LayerFerry/d14-044222/v37/summary.json` SHA-256 `f2adf118ea556e91c8fbbb422ebed662dc7c87274e3a90be45e498d7aaef9393`，EXE `0f7cf1f9e96d42b92c09e998ef0c5ceeeb0cbd810654ec63de48ce522454bec7`。
  - dev.38 `%LOCALAPPDATA%/LayerFerry/d14-044222/v38/summary.json` SHA-256 `76c7e8208521c189a0bc398189d9a33b1a2a96dadb0dfa1efddf66e4ef1f612d`，EXE `325248e5c3a26ac6caeb1c221684e4d71e88da17a3302706823a91da51b9d97d`。
  - dev.39 `%LOCALAPPDATA%/LayerFerry/d14-044222/v39/summary.json` SHA-256 `f9229349b5e7dab8b6c99e671efb93a95af5044056f648a5c19560c438a059a8`，EXE `bc8da19c3f36ab018b3dfd996e4dc1fa23923eb74ebc8e4a915efe31b9c37a3e`。

- dev.34–36 [工作站](docs/cuda-lab.md#v028-dev36)：Windows x64、Tiny 固定三檔，雙 RTX 2080 Ti 另跑逐卡八步。快照 `%LOCALAPPDATA%/LayerFerry/series-444a2c4/{34,35,36}.zip`，各版目錄另留 EXE。Z05 60 批 15840 slot，Z06 14 項預算，Z07 28 項與 16 負控通過。三版各十組 CLI 與 dev.33 相同，十二份共同數值報告另核 EXE 後與 dev.24 相同。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261；原生 Y03 長例受阻。重驗均 exit 1，不核發 T02/T03。
  - dev.34 `%LOCALAPPDATA%/LayerFerry/d14-044222/v34/summary.json` SHA-256 `b1aadd56418f6647dff5e6b09356baf79943b81485cede39595d320fc17b3b9a`，EXE `e7733f68a67e07a1b332b730b7fb2eceebedd6e674176764c815bab8b4be1bf8`。
  - dev.35 `%LOCALAPPDATA%/LayerFerry/d14-044222/v35/summary.json` SHA-256 `50eef17a3ba55add1423b76b33aa4213902e6f25a7bf00ad1c5da81a4ee59807`，EXE `187a0ba74c30bae8e98bfdb50c3545950fc48db861941dd0797c637125b00c6e`。
  - dev.36 `%LOCALAPPDATA%/LayerFerry/d14-044222/v36/summary.json` SHA-256 `0b8936e6503128298099537d30c3823b11d3a445b4057ccfaaab14b8fc29f0a9`，EXE `c4c4779b50101e85eba7330d7e062baa08a04192e32c9dff3b27fc25068b4d99`。

- dev.31–33 [工作站](docs/cuda-lab.md#v028-dev33)：Windows x64、Tiny 固定三檔，雙 RTX 2080 Ti 另跑逐卡八步。快照 `%LOCALAPPDATA%/LayerFerry/series-5adc840/{31,32,33}.zip`，各版目錄另留 EXE。dev.33 九組站與四切法通過，九種竄改均拒絕。三版各十組 CLI 與 dev.30 相同，十二份共同數值報告另核 EXE 後與 dev.24 相同。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261；原生 Y03 長例受阻。重驗均 exit 1，不核發 T02/T03。
  - dev.31 `%LOCALAPPDATA%/LayerFerry/d14-044222/v31/summary.json` SHA-256 `cabf26b28d2e3bc3c6be254c90ee0706712232e693a805d6214e48057e60128f`，EXE `dd9fa96bbd088331a659767d268b2f643f1ea9e3fb968ea14f5e5886ba933b9b`。
  - dev.32 `%LOCALAPPDATA%/LayerFerry/d14-044222/v32/summary.json` SHA-256 `0b60b1ef87feb0a8955879af7a31b05504f92ca3e71468853dfe1629a098830c`，EXE `4b54648145edaec073d3c9fb6df369bf7c0bf2657dccbe65fd8d68b75c44d9cd`。
  - dev.33 `%LOCALAPPDATA%/LayerFerry/d14-044222/v33/summary.json` SHA-256 `1fac09ff9d8db03eee30da6bee97e0145fd3f9984667e61d524b28217cf7423c`，EXE `c3f86fa44403e92eff2a4342986b8005db5a56ec5e7fbf2d8f0177df1df62a42`。

- dev.28–30 [工作站 CPU 逐站](docs/cuda-lab.md#v028-dev30)：Windows x64、Tiny 固定三檔、雙 RTX 2080 Ti 另跑逐卡八步。原始碼快照 `%LOCALAPPDATA%/LayerFerry/series-e5ecc47/{28,29,30}.zip`，各版目錄 target 留原 EXE。QSA、MoE、PLE 通過；各版 10 組 CLI 與 dev.27 一致，12 份共同數值報告另核 EXE 後與 dev.24 相同。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261；原生 Y03 長例仍受阻。三批重驗 exit 1，非正式 T03。
  - dev.28 `%LOCALAPPDATA%/LayerFerry/d14-044222/v28/summary.json` SHA-256 `22b72354625a411677b57782efd9ee3e784b5a319c58221614ff6dd02b22e4ed`，EXE `0a70a0dfa77908e59e365a5cb920c14175c13965c6325078c5cdfc10ea992f39`。
  - dev.29 `%LOCALAPPDATA%/LayerFerry/d14-044222/v29/summary.json` SHA-256 `fe33d259dbacab715a40956684f51598176d2eb66d31333e6cd1768b49aa705f`，EXE `0647db0b5bfe88c1f693eb5f5cc8ed1a46c20eff31664928474d2785b84514b2`。
  - dev.30 `%LOCALAPPDATA%/LayerFerry/d14-044222/v30/summary.json` SHA-256 `f546a4506f792c0ac00a5ff4095f906ec8ea897fc758d152a64756085be986a5`，EXE `c07e6bd857c401b1e2b8d1cbea6c7cd9e653ee866b4aae45142fdf885c35b209`。

- dev.25–27 [工作站 Y07](docs/cuda-lab.md#v028-dev27)：Windows x64、Tiny 固定三檔、雙 RTX 2080 Ti 另跑逐卡八步。原始碼快照 `%LOCALAPPDATA%/LayerFerry/series-0b1fa8f/{25,26,27}.zip`，版本目錄內留原 EXE。HC、RoPE、GDN 固定 CPU 測例通過；每版另驗 EXE 後 12 份共同報告與 dev.24 相同。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261；原生 Y03 長例仍受阻。整體重驗 exit 1。
  - dev.25 `%LOCALAPPDATA%/LayerFerry/d14-044222/v25/summary.json` SHA-256 `718a0f236e491a0659e42cc5dbb5ded5bb1bb247c9b45b3fdb435916e69a35a7`，EXE `a8e3553367245bb6b91c791ce799d4cff986d907b3b5d931d7233740f38e1950`。
  - dev.26 `%LOCALAPPDATA%/LayerFerry/d14-044222/v26/summary.json` SHA-256 `de7c6723e6c5b04042118c30e9ea06008ea4cf19a870390bad912eb8e709bfba`，EXE `b43ce71bd9cf6a503829c7c6c5d90bee9e68e655988046d510f0f036ff44d012`。
  - dev.27 `%LOCALAPPDATA%/LayerFerry/d14-044222/v27/summary.json` SHA-256 `18963773b34094b321c806899778762da2fa6b9172abc3f84cd40e53b36c7494`，EXE `87853f19b8faba15eeecea35952ef75ed5fd1f2a8bd4011261f3ade926e9a06e`。

- dev.22–24 [狀態、Y06、Y07 首批](docs/cuda-lab.md#v028-dev24)：Windows x64、固定 Tiny、兩張 RTX 2080 Ti 分卡八步。原始碼 `%LOCALAPPDATA%/LayerFerry/series-f10d036/{22,23,24}.zip`，對應解壓目錄 target 留原 EXE。逐版 11 份數值報告另核 EXE 後與 dev.18 一致；FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261，原生 Y03 長例受阻。重驗 exit 1，非正式 T03。dev.24 新增 34 站、450 呼叫、35 控制通過。
  - dev.22 `%LOCALAPPDATA%/LayerFerry/d14-044222/v22/summary.json` SHA-256 `e6a1fae2ca2c42d516a528679f89febc4f971bdf1636078f6078d11106f909b6`，EXE `8f3997897290a46848fba862f730e13e85841ab429b62eb1e053b9f841a0e4d1`。
  - dev.23 `%LOCALAPPDATA%/LayerFerry/d14-044222/v23/summary.json` SHA-256 `045614f0c03147aeef67a341009d27e7df6d1c41a736f5c597c93a8497e684e3`，EXE `60caf1d985f652d19b0a7b4ba482aec7a9d0c80ab052e1012ae640db083dd47f`。
  - dev.24 `%LOCALAPPDATA%/LayerFerry/d14-044222/v24/summary.json` SHA-256 `fa827af6e31cd1093554b9cbd8f765103c05d19c773a18f4c9c9cef4c6a23223`，EXE `07bb6f20c893461853e871e9fca7771d45952f29e66983ab0421b3ca0983aad7`。

- dev.19–21 [擴充準備](docs/multi-model-plan.md#dev19dev21-實作與驗證)：Windows x64、Tiny 固定三檔、雙 RTX 2080 Ti 分卡八步。原始碼快照 `%LOCALAPPDATA%/LayerFerry/series-f422441/{19,20,21}.zip`（不含權重），執行檔位於對應解壓目錄的 target。各自重跑工作站清單並核 1072 檔。與 d2e8737 逐欄比較 11 份數值報告，另驗執行檔身分，未見新差異。FP32 穩定 50/50、原生 48/50；Q8 穩定 261/261、原生 256/261；原生長例資格仍失敗。三批重驗 exit 1，非 T03。
  - dev.19 `%LOCALAPPDATA%/LayerFerry/d14-044222/v19/summary.json` SHA-256 `caf729f7d9cc02d1980a8ee7cf8dff63e9ec31010be9637652307bc0f2baeb20`，EXE `33f6065a232f3d89884bd2976b5cd0c7e02119c3c5809ed4f79df5db90d90323`。
  - dev.20 `%LOCALAPPDATA%/LayerFerry/d14-044222/v20/summary.json` SHA-256 `b9534f43c826c91001934d811d709326013668c8d70773cd8de9dd8cc1e7b051`，EXE `1bf5d4d7232a867c1cee131f9e7bedfece7ea434aa0a5cc8667737a3135b4ab8`。
  - dev.21 `%LOCALAPPDATA%/LayerFerry/d14-044222/v21/summary.json` SHA-256 `912ad0735a969fc8b2c85601bf2bc14d7a8068d366d7edbf353d6112abd1e7cc`，EXE `be7214ec6d704692f6bf2c39ff15dff9e432188838ec924b10bfbd5e9015c0d8`。

- v0.2.8-dev.18 [Y11 長例](docs/cuda-lab.md#v028-dev18)：`%LOCALAPPDATA%/LayerFerry/d14-044222/v18/summary.json` SHA-256 `3fc098d45882f7532c1edfd522cdc0677b283f2c37aea8349c9070324ef04abd`，suite `c08f433491d59ac167aac7a2e38d1961888c321bdf6ad66849002bb3467aaade`。工作站重跑兩次 Y11 報告相同；原生 256/261，穩定 261/261，整體 exit 1。另存 `stream18.json` 比測試版共同欄。

- v0.2.8-dev.17 [Y11 短例](docs/cuda-lab.md#v028-dev17)：`%LOCALAPPDATA%/LayerFerry/d14-044222/v17/summary.json` SHA-256 `a45da990da947afede7993b2e9143779c04b6a5501dc2c1972033dfd135d5097`，suite `4c7532333630c4cc6b01da4aeae8491683a75aa63218655b5d34b9f634fe3d72`。Q8 短例與完整數值 replay 通過；FP32 native 48/50，穩定 50/50，整體 exit 1。

- v0.2.8-dev.16 [同檔短例](docs/cuda-lab.md#v028-dev16)：`%LOCALAPPDATA%/LayerFerry/d14-044222/v16/summary.json` SHA-256 `b19619ac2f66f788ace5926091e33ca84f58d502e070c516e703fecdb69ef85f`，suite `fa6fe61b6a564458fb888034c0caeaeb286bd4d4752bb9bc7620ac0c90d69f17`，1058 檔核對一致。短例雙組 PASS、長例 stable PASS／native BLOCKED，重驗整體 exit 1。

- v0.2.8-dev.15 [同檔 Y03 長例](docs/cuda-lab.md#v028-dev15)：`%LOCALAPPDATA%/LayerFerry/d14-044222/v15/summary.json` SHA-256 `05076bd2ef205cf905f6a98bcef55012771c16b40425b183cd4739386946a9c3`，suite `d557cf0aed750be81b36d8a812cb8769e47eba1606060a81553cc46e024d9d1b`。沿用同層 a/b 獨立安裝重新產生 Y12 與資格報告；Rust stable PASS，native BLOCKED，驗收整體 exit 1。

- v0.2.8-dev.14 [Y12/Y03](docs/cuda-lab.md#v028-dev14)：`%LOCALAPPDATA%/LayerFerry/d14-044222/run/summary.json` SHA-256 `4d2ea4516283e2e8008d0041dac00e5db39d7a7691789d43f6d8ff5b34747ecb`，suite `f8cdc6797c2c455dddc6b56a6cad34c784c99222a19671c2072ba6da63d54985`，封存重驗 exit 1。保留同層 a/b 兩個獨立安裝。Y03 native BLOCKED、stable 284 次上游比對合格，尚未跑同檔 Rust 狀態候選。

- v0.2.8-dev.13 [工作站前置子集](docs/cuda-lab.md#v028-dev13)：`%LOCALAPPDATA%/LayerFerry/v028d13-30e7a81d/first/summary.json` SHA-256 `a54b3c00631c50b47b9a6d5ec70dd7f0cd5b0742ea8bdf22da6e1c1ab5d2926e`，suite `869a1ea0c84bb56b11a2198964339fdbdede75f0072477fb8afa2812f25d38ab`。稽核完整但 native FAIL。另跑同檔兩卡八步 `integrated/report.json`，不是 T03。

- v0.2.8-dev.12 [單檔整合](docs/cuda-lab.md#v028-dev12)：`%LOCALAPPDATA%/LayerFerry/v028d12-525fec44/integrated/report.json` SHA-256 `d245d7b9ca11a21d54a22ee97b3f4e39353d3ad1c7cd2f762b3a27663a32f157`。同一工作站 EXE 完成 schema 1 驗檔雙跑、CPU 兩組 FP32、兩卡各自八步；未建立正式 workstation suite_id、未放行 T03。

- v0.2.8-dev.11 [WDDM 配對](docs/cuda-lab.md#v028-dev11)：`%LOCALAPPDATA%/LayerFerry/v028d11-71eb4f64/budget/report.json` SHA-256 `21ccae146afcb9126ba9502334be581819152e5bdc3770b5f9e43610b21879d3`。CUDA 與 NVML 同卡仍不同；預算採最低值，常駐遙測不混用。正式工作站建置前置見 start-plan。

- v0.2.8-dev.10 [混合重載](docs/cuda-lab.md#v028-dev10)：`%LOCALAPPDATA%/LayerFerry/v028d10-2855e08a/reload/report.json` SHA-256 `30f517d1b7af12c7e19013b9e8d33821dcc76cc0f9ddba3c1b009937296aba9e`。198 次請求，24 次 arena 配置與釋放相符。第一卡首次卸載後差距約 0.043 GiB，後兩輪合計再少 81920 bytes。SMI 與 context 讀數不一致，不能據此估可用容量。

- v0.2.8-dev.9 [常駐隔離](docs/cuda-lab.md#v028-dev9)：`%LOCALAPPDATA%/LayerFerry/v028d9-f5b622b7/resident/report.json` SHA-256 `f40097c2bca053048fb358d0c7ad41a04e859c9fc30eb1c2f58614a1af128947`。兩卡 64 次短請求重設一致，第一卡全域可用顯存有波動，非長時間無洩漏證明。GPU 與 CPU native 仍 48/50。

- v0.2.8-dev.8 [停止測試](docs/cuda-lab.md#v028-dev8)：`%LOCALAPPDATA%/LayerFerry/v028d8-3b7d1c93/stops/report.json` SHA-256 `cd8becc992785d75144e2d20fbdd3993f882240dae4c06632083752891cd3d21`。12 次單分數干預、2 次未干預。矩陣兩模式結果同 dev.7；下一步同程序多請求回收。

- v0.2.8-dev.7 [分段提交](docs/cuda-lab.md#v028-dev7)：`%LOCALAPPDATA%/LayerFerry/v028d7-c5fa679f/matrix/report.json` SHA-256 `aa721bcad5da9e49be1c1edf93eec3f57231b6d4cb60b163f8a1d0eca3e52af2`。三種切段與逐列重試跨卡一致，兩組參考結果同 dev.6。下一步驗生成停止，另做多請求顯存回收。

- v0.2.8-dev.6 [同卡重試](docs/cuda-lab.md#v028-dev6)：`%LOCALAPPDATA%/LayerFerry/v028d6-0f510869/matrix/report.json` SHA-256 `64f0d24b329b684dc1ca8418f97d27b759ddb3fbb2400b376d94d15d44a187e6`。四次長例，兩對同卡；兩模式結果同 dev.5。下一步做真實分段提交，不是單純重排單步呼叫。

- v0.2.8-dev.5 [GPU 長例](docs/cuda-lab.md#v028-dev5)：`%LOCALAPPDATA%/LayerFerry/v028d5-a571328a/matrix/report.json` SHA-256 `2222a602ad2105f880ec9f686a4b665bbbdf7170408e3e3152f9117ca4f68425`。兩卡依序，第一卡正常、第二卡長例在位置 4159 半途回滾。50 個對照非 50 個獨立程序。native 78 個失敗欄位及首差位置與同版 CPU 相符，保留 exit 1。

- v0.2.8-dev.4 [隔離八步](docs/cuda-lab.md#v028-dev4)：`%LOCALAPPDATA%/LayerFerry/v028d4-b749c40b/confirmed/report.json` SHA-256 `a6811e0fd9000a069f908cb6cc75d3fe2d377a57eb511426a1c3c6613a9d6a08`。4 份追蹤首步吻合 dev.3；QSA 參考先依時間整理，保留原始排序差異。第 5 步前綴重試通過。CPU 原生仍 48/50，穩定 50/50。尚未放行長例或正式 T03。

- v0.2.8-dev.3 已另獲隔離整圖實驗核准。[八層單步](docs/cuda-lab.md#v028-dev3) `42 → 14510`；`%LOCALAPPDATA%/LayerFerry/v028d3-f46e153e/graph/report.json` SHA-256 `0b4647ee634abb551664f5f8d425bcf90b91bc9f72fffcb94aab738d7c3aeaef`，四份 `.f32` 對應四次執行。前置 `workspace.json` 僅驗工作區；正式 T03 未放行。下一步 dev.4 需真正維護非零位置、PLE 與 KV、停止 ID 和已提交前綴。

- v0.2.8-dev.2.1 [交接](docs/cuda-lab.md#v028-dev21)：`%LOCALAPPDATA%/LayerFerry/v028d21-3223aa93/workspace.json` SHA-256 `18dbc52c20b9c933bdd71c076f6445d90d56daf8f85fbd7c9a7b3d94c0ef2db5`。固定資料回放，非模型計算。待明確核准 dev.3 的獨立八層整圖試驗，不更動正式 T03。

- v0.2.8-dev.2 [工作區](docs/cuda-lab.md#v028-dev2)：`%LOCALAPPDATA%/LayerFerry/v028d2-62faa515/workspace.json` SHA-256 `ffd88f35dd06295956c09a8bd8e7d1b505026d6e57070a19b144058fddcaa986`。workspace PASS，graph/T03/release 均 false。修尾端對齊少算 120 bytes，保護區涵蓋 padding；下一步須另核准隔離整圖，不能直接改舊判定。

- v0.2.8-dev.1 [邊界算子](docs/cuda-lab.md#v028-dev1)：`%LOCALAPPDATA%/LayerFerry/v028-954129c9/final/report.json` SHA-256 `42ccd63d9ccc19aaad092f2e3aaa521ca5359685beabe20d916ad40d9a3ab626`，另有 `ops`、`qsa`、`gdn`、`moe` 和 CPU 雙模式報告。現有 admission 限單站，禁止把此紀錄解讀為整圖放行。

- v0.2.7 [MoE](docs/cuda-lab.md#v027)：`%LOCALAPPDATA%/LayerFerry/v027-64fbc5b9/strict/report.json` SHA-256 `718216d0fb4b43e5b9fe74be95d74c84b3598554d36b78d747641ba727c7d983`，同批 `ops`、`gdn`、`qsa` 及 CPU 雙模式回歸。原生失敗不變，下一步 v0.2.8 前先核對隔離整圖範圍和 T03 條件。

- v0.2.6 [QSA](docs/cuda-lab.md#v026)：`%LOCALAPPDATA%/LayerFerry/v026-9ed13cf6/final/report.json` SHA-256 `2d3107ffda971adc457fcd110ebcc56c18aad9a5a29024da7d22dd05d7bc52fb`，同批 `gdn/`、`ops/`、`native.json`、`stable.json`。CPU 原生仍 48/50，穩定 50/50，與 v0.1.34 各自只差 exe。下一步 v0.2.7 隔離 MoE。

- v0.2.5 [GDN](docs/cuda-lab.md#v025)：`%LOCALAPPDATA%/LayerFerry/v025-9f455d6f/final/report.json` SHA-256 `f4c250a954fac41c8cc154ce0ce718ba23dd9cbe649f97dee355e94bf6b41aa3`，另有 `ops/report.json`、`stable.json`、`native.json`。CPU 兩組只改 exe，原生仍 FAIL。下一步 v0.2.6 QSA 和 KV 單站，不接正式推論。

- 2026-12-23 v0.2.4 [CUDA 基礎算子](docs/cuda-lab.md#v024) 在兩卡各自通過。`%LOCALAPPDATA%/LayerFerry/v024-71c16a12/final/report.json` SHA-256 `32f128e602bab65a77e416f5404edd89f0f7f5a7013eefc69180679fc0518e58`，同批 `native.json`、`stable.json` 是 CPU 對照。下一步隔離 GDN，不代表正式 T03。

- 2026-12-23 v0.2.0–0.2.3：在 `8a6539a` 之後開始 [CUDA 隔離實驗](docs/cuda-lab.md)。`%LOCALAPPDATA%/LayerFerry/v023-lab-f8f11ed1/report.json` SHA-256 `2bfc7a178e3ba02b0502ac9f23828f2a72624e2e455ca5f43ac8569e5a746212`。兩張 sm_75 分開測，不是 T03、T04。下一步 v0.2.4 GPU 基礎算子須先確認範圍與 nvcc 工具鏈。

- 2026-12-23 v0.1.34 [實驗基準](docs/tiny-cpu.md#v0134-cpu-實驗基準)：`%LOCALAPPDATA%/LayerFerry/v0134-gate-01/verified/summary.json` SHA-256 `fa198439dd753ac22fda84eda17b7528bc6b2a65d7695576a88ea3646efaf244`，採 `confirmed/admission.json`，不是第一次漏跑兩項的 `check`。兩份 FP32 報告除 exe 外與 v0.1.33 完全一致。experiment=true，原生 FAIL，T03 和 release=false。只限獨立裝置、配置、傳輸及矩陣實驗。

- 2026-12-23 v0.1.33 [CPU 收尾](docs/tiny-cpu.md#v0133-cpu-收尾)：`%LOCALAPPDATA%/LayerFerry/v0133-close-01/verified/summary.json` SHA-256 `f12e9c8b50a63c80cd7e1fd1cd08f4455baa81c4ee42fb1e8495db410486a147`，reports 相對於 LayerFerry。`close-v0133-01/refs` v2 通過，初次摘要浮點轉寫失準，採 `close-v0133-02/close.json` 和 `v0133-diagnosis-02.json`。118 Rust、166 Python、3328 連續請求。原生 48/50、Y11 256/261、Y03 原生未核發；穩定全過。最終 FAIL 1，後續不可直接放行 T03。

- v0.1.30 推送前修正：phase1 封存格式 v2 綁定目錄位置與身分。舊 v0130-phase1-01 及其摘要保留為歷史，不能直接續跑或當成修正版證據；下次需重新 --prepare。

- 2026-12-22 v0.1.30 [CPU 基準](docs/tiny-cpu.md#v0130-cpu-基準與續跑)：`%LOCALAPPDATA%/LayerFerry/v0130-phase1-01/verified/summary.json` SHA-256 `b34c370f17138aba48b17c823ac588fcba9299434eb4acf46f875baec7c94798`。`references` 完整，另啟程序續跑 `candidate` 和 audit 都 FAIL 1；兩個原生失敗與 78 處差異全相同，穩定 50/50。Rust 114、Python 154。不可重用失敗批；CUDA 仍受 T00–T02 阻擋。先處理 Y03 原生參考資格，不放寬容差。

- 2026-12-22 v0.1.26 [K06 短例](docs/tiny-cpu.md#v0126-k06-短例驅動)：`%LOCALAPPDATA%/LayerFerry/v0126-k06-01/verified/summary.json` SHA-256 `a7ddbc47623164c7a56d191c193d521a6a73a870ae27096188fb9fcef195955a`。採 `final/result.json`，非試跑 short 或破壞副本 damage。Rust plan 只預檢；外部測試驅動 31/31、複查通過。下一步整合長例雙選列和失敗封存，保留 Y03 缺口。

- 2026-12-22 v0.1.25 [Y12 長序列](docs/tiny-cpu.md#v0125-y12-長序列重建)：`%LOCALAPPDATA%/LayerFerry/v0125-long-01/verified/summary.json` SHA-256 `d89acf8c2251c3828856c8ded57c93da7d8d8f55218f0c0c340bde8df5276fb9`。兩環境雙選列各 50 份重建及末列比對成功，Rust 原生 48/50、穩定 50/50，未改數值路徑。下一步 K06 schema 2，保留 Y03 原生長例及 OS 隔離缺口。

- 2026-12-22 v0.1.24 [Y12](docs/tiny-cpu.md#v0124-y12-離線重建)：`%LOCALAPPDATA%/LayerFerry/v0124-y12-01/verified/summary.json` SHA-256 `cb5961ce8c25c68104b52248175216708d42b09c54d0e1a77924d77c6c98d0e4`。外部 offline-y12-312-01、y12-A-01、y12-B-01 各 43 項，兩環境各 31 份 NPZ 符合封存 native。Rust 112、Python 134。下一步 Y12 長序列重放、K06 schema 2；保留原生 Y03 長例未合格。

- 2026-12-22 v0.1.23 [T01 V1](docs/tiny-cpu.md#v0123-p1-合成參考)：`%LOCALAPPDATA%/LayerFerry/v0123-p1-01/verified/summary.json` SHA-256 `54b520d285a30d686982d5d33f90c3620cfea3915e40969f78df759af6ef1c7f`。合成 52 列、117 抽查與六負例、16 組分段重放通過，兩次五檔相同。Rust 112、Python 129，Tiny FP32 原生 48/50、穩定 50/50。下一步 Y12 離線安裝材料與環境核對，保留原生 Y03 長例缺口。

- 2026-12-22 v0.1.22 [S08-01](docs/tiny-cpu.md#v0122-s08-01-雙來源切換)：`%LOCALAPPDATA%/LayerFerry/v0122-roots-01/verified/summary.json` SHA-256 `df050da463be8cfc55c60ec804082899f10dc1e6e6db3fba179ede33aaae8e21`。修正改名後誤認可攜根。兩組同碟檔案，A/B/A/B 未選根零開檔零讀取、正式 CLI 11 案與兩組雙跑。Rust 112、Python 121。FP32 原生 48/50、穩定 50/50。下一步依 T01 補 52 列合成參考與六種首差負例，不將同碟當成 K17。

- 2026-12-22 v0.1.21 [S08-10](docs/tiny-cpu.md#v0121-windows-cpu-可攜版)：`%LOCALAPPDATA%/LayerFerry/v0121-portable-01/verified/summary.json` SHA-256 `3c09a2745249cbf76a65c547088d3bf076c9786882a127cda95b6f7caf9b2932`。可攜包三檔、路徑映射、靜態 CRT，13 個情境通過。Rust 109、Python 119，FP32 原生 48/50、穩定 50/50。下一步 S08-01 兩個實體來源的新租約與未選根零讀取；同機臨時搬移不當成異碟證據。

- 2026-12-22 v0.1.20 [K04](docs/tiny-cpu.md#v0120-k04-內部取消)：`%LOCALAPPDATA%/LayerFerry/v0120-cancel-01/verified/summary.json` SHA-256 `cb60e001544a13f04b19eb12c0bce6b50a1078ed44babdf459806f8b99234cd8`。修正前置清單／可攜標記、完成後取消的首因與內層碼。正式 CLI 三次 CTRL_BREAK_EVENT 後四項清理為零，重跑全過。Rust 109、Python 113，FP32 原生 48/50、穩定 50/50。下一步 S08-10 可攜封裝與 CPU 依賴稽核，T00 尚未全放行。

- 2026-12-22 v0.1.19 [K04](docs/tiny-cpu.md#v0119-k04-外部逾時)：`%LOCALAPPDATA%/LayerFerry/v0119-k04-01/verified/summary.json` SHA-256 `83c75e94f7a45897d64c7f505d8c7d16edae7ca191c19f3a2da960919ef923a7`。獨立測試程序逾時後實際終止，130,056 ms，鎖釋放且無第二批。正式 CLI 六次驗檔正常，Rust 106、Python 112，FP32 原生 48/50、穩定 50/50。下一步 K04 內部取消與來源釋放，外部終止不等於內部排空。

- 2026-12-22 v0.1.18 [K02](docs/tiny-cpu.md#v0118-k02-中斷與撤銷)：`%LOCALAPPDATA%/LayerFerry/v0118-k02-01/verified/summary.json` SHA-256 `7593c658d76616994b617508f7a6599414bfdc73d346bcb35f042945d8779646`。寫入中斷與發布前損毀、並行讀者、監督端七種副本情境，Rust 106、Python 112。FP32 原生 48/50、穩定 50/50。下一步 K04 外部監督逾時與程序退出證據，尚未測真實強制中斷。

- 2026-12-22 v0.1.17 [T00 監看](docs/tiny-cpu.md#v0117-t00-監看與-cpu-缺口)：`%LOCALAPPDATA%/LayerFerry/v0117-audit-01/verified/summary.json` SHA-256 `d2457d7a1da117a5d7f5e7cbf6f35ad92b4cb5df448bdaf34b7e65fb417c8549`。PS 5.1 轉存時先保留 Handle；三種路徑同一實體各兩次，拒八種錯誤回條及錯清單。Rust 105、Python 110；FP32 原生 48/50、穩定 50/50。下一步補 K02 發布中斷與撤銷，不把離線讀者當並行驗封。

- 2026-12-22 v0.1.16 [Y07 LM Head](docs/tiny-cpu.md#v0116-y07-lm-head)：`%LOCALAPPDATA%/LayerFerry/v0116-head-01/verified/summary.json`（SHA-256 `d833269573eff92ce2b8c47b926ffe95b9054c3e47604f6849452dd37249a116`）。單站、串接各 9 列，全詞彙逐項及 argmax 通過；正式 CLI 四前綴八次通過。矩陣截短、末列溢位、錯用嵌入、錯列與雙停止 ID 已驗。Rust 105、Python 106，原生七例未變。下一步依 T00–T02 清查 CPU 驗收缺口，尚未放行 CUDA。

- 2026-12-22 v0.1.15 [Y07 PLE](docs/tiny-cpu.md#v0115-y07-ple)：`%LOCALAPPDATA%/LayerFerry/v0115-ple-01/verified/summary.json`（SHA-256 `1fe8e1e8e2b2ddfe3588477f9777b6af4c91c662cc92fdabe7a60cfd6c0ec176`）。上游與 F08 共 20 列、16 欄，8 組正常與 4 組故障對照符合預期。截短表和卷積污染均可回滾重試。Rust、Python 各 100，原生七例差異未變。Y11 新增四個 PLE 欄位，`trace-compat.json` 核對 261 筆舊欄位。下一步 LM Head 全詞彙輸出驗證。

- 2026-12-22 v0.1.14 [Y07 MoE](docs/tiny-cpu.md#v0114-y07-moe)：`%LOCALAPPDATA%/LayerFerry/v0114-moe-01/verified/summary.json`（SHA-256 `8982f616d3377a4e7077939d3f1b05d872b0351e1f09c9c5e488a8da32ef19f7`）。主組 64 例命中 229 種層與專家配對，額外合成組 64 例涵蓋 256/256；24 個比對器負例、八層共享倍率隔離及第 7 層回滾重試通過。Rust 96、Python 92，原生七例差異未變。下一步 PLE 逐站核對。

- 2026-12-22 v0.1.13 [Y07 HC](docs/tiny-cpu.md#v0113-y07-hc)：`%LOCALAPPDATA%/LayerFerry/v0113-hc-01/verified/summary.json`（SHA-256 `8c02266da4cdd35ac3707ea1da8cd2965a8d39bb4648127790ac9ca60a630d8d`）。單站及串接各 153/153，17 個隔離對照，投影溢位和整票回滾、重試通過。Rust 92、Python 85，原生既有七例未變。下一步 Router、Expert、Shared 逐站驗證。

- 2026-12-22 v0.1.12 [QSA 同分選列](docs/tiny-cpu.md#v0112-qsa-同分選列)：`%LOCALAPPDATA%/LayerFerry/v0112-native-01/verified/summary.json`（SHA-256 `4fe8f0064c95f067b060f24cd04935a17d89d1e2ef5f747935833df92e36c0c8`）。正負零反例已修正。上游只更換同分組後 136 筆與穩定組一致，快取 12 次通過；七例未修改原生差異保留，非原生全過。Rust 89、Python 79。下一步 HC 逐站驗證。

- 2026-12-22 v0.1.11 [Y07 Embedding 與 RMSNorm](docs/tiny-cpu.md#v0111-y07-embedding-與-rmsnorm)：`%LOCALAPPDATA%/LayerFerry/v0111-norm-01/verified/summary.json`（SHA-256 `cb69ba4408dd0ae16cf3245216e101fd6601cc50b937a0ca5dc1a53b2a362b59`），核對 23 份報告與清單、126 個來源。`norm-reference/` 的獨立輸入與 `verified/norm/` 的測試圖候選分開留存，另起目錄重跑四檔逐位元相同。原始及合成嵌入核對 0、42、248319，圖與正式 CLI 都拒絕 248320。34 站單站與串接各 450/450，另有 170 組合成輸入、35 個故障對照。壞嵌入布局、正規化溢位不提交；重送狀態與冷重算一致。Rust 88、Python 74。原生 FP32 48/50、Y11 256/261，兩組穩定選擇各 50/50、261/261；和 v0.1.10 相比沒有新增差異。Y03 長原生仍不具參考資格。下一步把 HC 四路混合、注入與末端輸出從既有觀察重算擴充為獨立凍結輸入的逐站驗證，T02 未結案。

- 2026-12-22 v0.1.10 [Y07 GDN](docs/tiny-cpu.md#v0110-y07-gdn)：`%LOCALAPPDATA%/LayerFerry/v0110-gdn-01/verified/summary.json`（SHA-256 `62300bc8a5e7f284a8ec6a23e7bca5b11c057ad505c063d737d60066416de6de`）核對 18 份報告及清單、120 個來源。`gdn-reference/` 是獨立參考；`verified/gdn/` 是 Rust 測試候選；兩組 FP32 整圖共用 `verified/layerferry.exe`。六層 GDN 單站、整段、分段各 468/468，22 欄的整段和分段結果逐位元相同。新增歷史長度、非有限值、衰減與平方和溢位保護，3+1 注錯回滾、取消和重試通過。Rust 84、Python 62。原生 FP32 48/50、Y11 256/261，失敗案例與 v0.1.9 相同；穩定組分別 50/50、261/261。Y03 長原生資格仍未通過。下一步補 Y07 嵌入與 RMSNorm 的獨立對照、錯列及漏 epsilon 首差；T02 尚未結案。

- 2026-12-22 v0.1.9 [Y07 RoPE 與 QSA](docs/tiny-cpu.md#v019-y07-rope-與-qsa)：`%LOCALAPPDATA%/LayerFerry/v019-y07-01/verified/summary.json`（SHA-256 `f576350bc9718df7ced45a22bb8d769f5413238c1db46f855f6a2075a7cfb62f`）列出最終證據，使用 `reference-v2/`、`verified/qsa/`、`verified/layerferry.exe`；`release/`、`reference/`、`verified/trial/` 是中間版本。選擇器按 M 限制可見組，QSA 消耗尾鍵前先驗位置，拒絕非有限索引和新壓縮鍵；6+3 注錯、取消與重試通過。兩種輸入與兩層單站、串接各 92/92；8,212 列遮罩一致。Rust 79、Python 51。正式 FP32 穩定 50/50、原生 48/50，測試混合穩定 261/261、原生 256/261。未放寬容差；長原生 Y03 資格未通過。下一步補 Y07 GDN 逐站、3+1 與故障首差，仍在 T02 CPU。
- 2026-12-21 v0.1.8 [Y03 分段與冷重算](docs/tiny-cpu.md#v018-y03-分段與冷重算)：以 `%LOCALAPPDATA%/LayerFerry/v018-y03-01/verified/summary.json`、`verified/layerferry.exe`、`qual-*` 為準，`release/` 是修正 Z06 長探針前的中間版。先核 v0.1.7 `b2-*` 封存與獨立 A/B，再驗 Rust。正式 `commit_span` 檢查 1–512 列、絕對游標與快取結構。短例原生／穩定各 156/156；長例穩定 139 個共同前綴 × 兩種切法，278 次通過。原生 A/B 自驗於 M=2,052 第 7 層失敗，固定有效分數只改遮罩寬度即可使同分淘汰組改變；該包拒用於 Y03。未改 QSA 同分規則或容差。Rust 69、Python 35 項通過；正式 FP32 與 Y11 兩組逐列結果維持 v0.1.7。下一步按第 08 章補 Y07 的 RoPE 異軸、QSA 因果遮罩與故障首差，仍在 CPU 驗收。

- 2026-12-21 v0.1.7 [Z06 串流核對與留存](docs/tiny-cpu.md#v017-z06-串流核對與留存)：`%LOCALAPPDATA%/LayerFerry/v017-z06-01/` **以 `release/summary.json`、`release/layerferry.exe`、`b2-*` 與 `after-*` 為準**。`final/` 是只驗末列 KV 的中間版，`verified/` 是完整狀態抓出路由錯選、修正前的版本。B 的第五個分塊內，零起算 position 2187、layer 2，第八／九位機率差一個 FP32 間距；改八路 FP32 累加後由 12 號修為 14 號。Rust 63 項、Python 24 項（含 Z06 15 項）通過；兩個短組各 39 個前綴再冷算一遍。長例穩定 139/139，原生於獨立 M=2,052 探針停止。正式 FP32 穩定 50/50、原生 48/50；Y11 穩定 261/261、原生 256/261。原生失敗不得視為通過。T02 下一項優先核對 Y03 原票內抽列／切票／A 冷重算與重送舊 ID 等故障；仍非 CUDA 或正式 GGUF。

- 2026-12-21 v0.1.6 [Z05 CPU 雙端派送](docs/tiny-cpu.md#v016-z05-cpu-雙端派送)：測試限定，兩執行緒模擬，39 列整圖與六組漏槽回滾通過。NumPy 60 批、15,840 槽次，三次報告一致。Rust 57 項通過。`%LOCALAPPDATA%/LayerFerry/v016-z05-01/` 以 **`final/summary.json`**、`final/dispatch.json` 和 `y11-final/report.json` 為準，根層 CLI 和 `y11/` 是加上整圖驗證前的版本。正式 CLI `2fc1c98749a1022e2510247165973dd746aba745486dbdab92c4528cd39cfea3`，無預設功能的派送測試程式 `03cea5cd7b3335203ca13715229c0819dc6bf081fee0bc7f50348fed0c289936`。FP32 本輪重建兩組參考；混合長例核對後沿用 v0.1.5 的獨立參考。原生未通過位置維持 FP32 兩案和混合五點，穩定組皆通過。T02 待辦首先是第 03 章 Z06 證據留存、配額與中斷負例；沒有主張 CUDA 派送或正式放行。

- 2026-12-21 v0.1.5 [Y11 長例與 MoE 修正](docs/tiny-cpu.md#v015-y11-長序列與路由)：`%LOCALAPPDATA%/LayerFerry/v015-y11-long-01/`。只讀 `q8-native`、`q8-stable` 對照兩次候選；`candidate-01` 為修正前（自由生成 M=4,151 專家 5、11 反序），`candidate-02/report.json` 為修正後（穩定 261/261、原生 256/261，測試程式 `e8d758ea50ce9dd4a9f11c5d05e1ecbcbaccbb3ae64d11c0598621fc381ab378`）。`history-prefill` 驗證第 3 層提示選列影響後續第 7 層。FP32 正式 CLI 以 **`final/`** 為準，SHA-256 `7c7f0314b2c466225a2395e4cc1915dfc8a6682560c62f60ab20a8b3918b1946`，穩定 50/50、原生 48/50；根層 CLI 為修正前。Rust 48 項通過，另含混合長例檢查器四個 Python 測試。T02 未結案，下一項可按第 04 章 Z05 驗混合派送分母與缺槽。

- 2026-12-21 v0.1.4 [Y11](docs/tiny-cpu.md#v014-y11-混合精度測試)：Rust CPU 混合 Tiny 限測試端，八層 routed down 以 Q8_0 儲存，按選中專家還原 FP32。`tests/reference/quant.py` 比對 8,192 塊、256 個矩陣向量積、四個末列與八步生成通過。K07/X04 僅合成派送編碼。正式 CLI 仍為 FP32；`%LOCALAPPDATA%/LayerFerry/v014-y11-01` 內 y11.json、native.json（48/50）、stable.json（50/50），CLI SHA-256 `0b8e050135251e2351a5b9b38c7d340b19d546465dda684f880febc96fe67301`。後續補混合長序列和故障矩陣，T02、T09 未結案。

- 2026-12-21 v0.1.3 測試補強：[PLE/HC](docs/tiny-cpu.md#ple-與四路-hc-檢查) 使用專案外 ref312，三組分塊、單路探針、卷積脈衝、八個負例通過。Rust 39 項，`%LOCALAPPDATA%/LayerFerry/v013-ple-hc-01` 保存 ple-hc.json、stable.json、native.json，穩定 50/50、原生 48/50（2,052、2,053），CLI `b79b79a3a3d3b169b356427a2904d9171c7a65b2520e9ce388e451958bfe928b`。新增觀察點限 cfg(test)，不變更正式計算。T02 仍需 Y11 量化與派送驗證及正式報告。

- 2026-12-21 v0.1.3：QSA 依 Z07 保留帶位置的原始尾鍵。Rust 逐列至 2,053，八個取消回滾及續算邊界通過。NumPy 由實際層輸入逐步驗 39 列 GDN 與 QSA、七種負例，見 [狀態測試](docs/tiny-cpu.md#v013-gdn-與-qsa-狀態核對)。本機 `%LOCALAPPDATA%/LayerFerry/v013-full-01` 中 `stable-final.json` 50/50、`native-final.json` 48/50（2,052 與 2,053 選列差異），最終 CLI SHA-256 `7d918f525ccf78818138de4e4308e8996ee6680091cc78270a8a5793b6d1e2a5`。狀態證據來自測試版；不涵蓋快照匯入、主機外移或 GPU。後續補 PLE、HC 獨立核對，T02 尚未完整放行。

- 2026-12-21 v0.1.2 重新建置 CPU release，執行檔 SHA-256 `841426b3cb9d516a7c6d19d8d9cd513066b764a7aadc46b7cb9bded2f866b1ca`。以 `%LOCALAPPDATA%\LayerFerry\ref312\Scripts\python.exe -I` 重建兩組上游參考；本機 torch 2.14.0+cu126 複製到隔離環境，非 Y12 wheel 鎖。報告 `%LOCALAPPDATA%\LayerFerry\v012-full-01`。stable 50/50，native 48/50（2,052、2,053 QSA 選列差異重現），兩組長生成通過。新增 [NumPy MoE 檢查](docs/tiny-cpu.md#moe-單算子重放) 39 前綴 × 8 層通過。下一步處理 GDN、QSA 內部狀態與其他算子。

- 2026-12-21 v0.1.2 加入 `all_rows` 短序列逐前綴和分塊核對，涵蓋現有 RowTrace 與末端全詞表。這是同一 Rust 計算圖的自洽性檢查；下一步以獨立算式核對 Y07 算子，另驗內部快取狀態，不能視為 T02 全部放行。

- 2026-12-21 開發決策：現階段沿用固定隨機權重 Tiny Qwen4 MoE，保留 Qwen4 核心計算路徑，不另訓練對話模型。以逐站數值、路由與序列狀態驗收推論引擎，不以回答語意評分。先驗 CPU，再驗單卡與雙卡；正式 35B 另做實機驗收。

- 2026-12-21 v0.1.1 補 T02 的 [重放與停止測試](docs/tiny-cpu.md#v011-重放與停止測試)。`cfg(test)` 限定，不能當成 K06 正式套件、T09 報告或 GPU 證據。下一步補逐站與全列診斷。

- 2026-12-21 以 Windows x64、Rust + CUDA、Qwen4 MoE 為單一引擎方向。[v0.1.0](docs/tiny-cpu.md) 已跑通固定 Tiny 的 Rust CPU FP32 載入、位置狀態及貪婪 ID 推論。Python 僅做獨立參考。CUDA、GGUF、分詞和磁碟查表仍按[開工計畫](docs/start-plan.md)推進。
- 2026-12-21 [模型庫設計](docs/architecture.md#專案目錄與模型管理)選定根 `models/`，可明選外部磁碟。entry 定位副本，profile 限定規格，完整內容決定模型身分。每個實例只載入一組來源。搬家或換版須重查租約、路徑能力與預算。開發版依執行檔的完整建置後綴找根。可攜版用標記，明確位置優先。庫根不存在和缺少所選模型要分開報錯。
- [T00 的三種證據](docs/design/08-verification.md#k05-驗檔和搬移的分別放行)分開判定。空庫只能驗控制流程，一份真實三檔可驗兩次，實體搬移另取證據。先排空來源才發布整批。模型識別與磁碟條件不同，換磁碟依 [K17](docs/design/07-runtime.md#k17-換位置後的續跑判定) 重驗相依結果。

- T00 只驗 Tiny 三檔，T01 是隔離的 Python 參考，T02 驗 Rust CPU。T03 才編入 CUDA。兩種建置的模型身分可相同，建置和套件身分不同，依 [Z11](docs/design/07-runtime.md#z11-整批證據與續跑)禁止跨建置引用成功批次。
- Tiny 的 [QSA 同分](docs/design/04-experts.md#y02-同分與排名邊界)在固定公式前綴 2,052、2,053 已實際觸發。原生 topk 可選不同區塊。先保留原始結果，再讓上游在選取前啟用穩定排序，兩條參考都重跑。相同下一個 ID 不足以證明注意力相同。
- [計畫 schema 2](docs/design/03-placement.md#k07-混合派送的核心識別)把計算者和布局列入核心鍵，不改來源清單及 T00 的 schema 1。Tiny FP32 與混合 down 共用來源身分，[布局摘要](docs/design/04-experts.md#k08-混合量化的來源與布局)和狀態分開。換版時 CUDA 工作者歸還自有池和 context 後才退出。
- 比較 Strata 時需區分模型格式、啟動器與實際引擎。主程式碼目錄的 BUILD.json 無法單獨識別另行安裝的引擎。
- [Strata 模組對照](docs/strata-audit.md)以固定提交為準。獨立 q4lite 仍有原始碼，v0.2.35 的打包規則已改。分層時 Main 是末段，應以實際卡序與 UUID 核對，不能從編號推斷。
- 雙卡啟動參數只表示使用意圖。用服務狀態核對引擎版本、遙測的啟動紀錄核對切層，再用裝置事件量重疊時間。啟動時的均勻專家排序表也不能當成工作負載的路由熱度。
- Qwen4 的 UD-Q8_K_XL 可共用檔名含 Q6 的 Q8_0 PLE 分片。依明確清單、分片序號、張量角色及完整雜湊核對。區分原始 41 層、40 層主網路與獨立草稿權重，避免重複計算。見[本機調查](docs/qwen4-workstation.md)。
- 2026-12-21 [八組量化目錄](docs/qwen4-quantizations.csv)顯示同為檔案分類 15 的 UD-Q4_K_M 與 XL 使用不同的專家編碼。三類第二片分別是 IQ4_NL、Q5_1、Q8_0，每列 72、96、136 bytes。首軸整除、步幅及 256 KiB 檔尾逐表核對。共用第二片仍須隔離主模型狀態。[九版容量試算](docs/design/03-placement.md#s03-單一模型的規劃與預算)按第二片完整摘要分三組，理論可減少 97,282,180,224 bytes 的重複檔長。來源範圍見 [Q02](docs/design/02-gguf.md#q02-分片與量化區塊)。
- 分層時同時計入 QSA 索引、KV、GDN 循環與卷積、PLE 歷史。按卡檢查容量。Windows 處理器群組與實體封裝可不一致，GPU peer access 必須雙向探測。
- 原始兩片有 912 個張量。第一片主網路 881 個張量拆成 1,021 個邏輯視圖，與本機 trunk 目錄吻合。切片不增加權重 bytes。tokenizer 的 EOS 248046 與 PLE 的歷史分隔 ID 248044 用途不同。見[載入規格](docs/design/02-gguf.md)。

- 2026-12-20 [本機 b11941 探測](docs/design/02-gguf.md#本機-b11941-詞表探測)以明確清單讀到兩片目錄，但詞表不認得 `qwen4`。預先切詞仍無法跳過該載入器。該結果不代表 Rust 的輸入能力。正式 Q8 必須獨立驗詞表、分詞、固定 ID 和 logits。
- 4,096 個輸入生成 128 個 token 時，最後一個輸出可能尚未送回模型。回復時分開追蹤已提交位置與待處理 token。QSA 舊頁外移後仍須可選取，僅還原 KV 不足以重建其他層的狀態。見[狀態契約](docs/design/05-context.md)。
- 同一個 KV 常駐上限可能搭配只存舊頁或主機全量鏡像。整層暫存、圖捕捉、轉換精度和輸出列均會改變峰值，須按[實際布局](docs/design/03-placement.md)重算。末層若裁列，路由指派數也要依實際列數核對。
- [小模型參考值](docs/design/08-verification.md)可抓出頭配對、前文分隔與選區塊等錯誤。通過離線公式不能證明真實 Q8 的精度、CUDA 能力或速度。
- [Tiny Qwen4](docs/design/02-gguf.md#tiny-qwen4-來源與張量驗證) 固定 63b03285，398 個張量。PLE 按 128 個分塊的數字序取 BF16，每列 2 bytes。停止集合為 248044、248046，僅 248044 分隔查表前文。不得套用 Q8_0 的列寬或將隨機權重當作品質基準。
- [Tiny 驗收](docs/architecture.md#tiny-十四項驗收補充)以無快取前綴核對有狀態分塊。KV-A 的 256+1+1 是三張正式票。路由先全體 softmax 再按入選八位總和正規化。原生上游的 CPU 拼表不能證明外部磁碟查表。
- [Tiny 文字映射](docs/design/02-gguf.md#t00-識別碼對照)以 334 筆啟用來源建立描述。28 份一般正規化加一，6 份門控直接用權重。原生 GDN 的 V 頭 h 配對 Q/K 頭 floor(h/2)，轉成交錯布局後才按餘數配對。不可重複轉換 gamma 或衰減參數。
- Qwen4 Q8 的 n-gram 表留在來源檔按列讀取，投影與歷史跟隨消費層。本機第二片資料從 byte 192 開始，Q8_0 每列 136 bytes，可能跨 4 KiB 區塊。每 token 2,176 bytes 是有效資料量，磁碟要求、快取和 GPU 傳輸另計。見[分配與唯讀測例](docs/design/06-model-placement.md)。
- [步驟中止](docs/design/05-context.md#f04-提交後的失敗與交付)只丟棄本步私有結果。單步重試須保留前一步尚未寫出的已提交輸出。交付進度不使運算票過期，快照同時核對[兩個版本](docs/design/05-context.md#n01-運算版本與交付進度)。原生讀取已完成時仍可能有[尚未返回的取消呼叫](docs/design/06-model-placement.md#n04-取消與讀取槽回收)。
- 100% GPU 專家組沒有 CPU 路由。比較[長文 KV 配置](docs/design/03-placement.md#f14-長文同長度對照)時，保持兩路相同的專家清單、精度與輸入。本機 Q8 每卡可用 20 GiB 的假設下，1M 完整 KV 即使只留 75% 專家在 GPU，各卡已知餘額也僅約 84／125 MiB，仍未計齊工作區。

- 第 20 層的[路由反例](docs/design/04-experts.md#n03-跨裝置的精度邊界)顯示合成輸入多一次 FP16 捨入就能改變第八位專家。比較切點要固定轉型位置。相同 INT8 KV 的搬移結果一致，仍須[另驗編碼品質](docs/design/08-verification.md#n07-kv-編碼的品質對照)。
- 本機 Q8 的[草稿層專家](docs/design/02-gguf.md#x10-草稿專家切片與所有權)每個 BF16 投影步幅 2,097,152 bytes。誤套主層 Q8_0 步幅會讓專家 32 落在專家 17 的起點，區間合法仍可能讀錯內容。驗證時同查型別、完整覆蓋與切片內容。