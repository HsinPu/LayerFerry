# 第一版唯一支援：Qwen3.8-Flash-Next

來源：[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)，選用 Q2_0。主分片 37,623,740,192 bytes、查表分片 28,800,138,432 bytes，共 66,423,878,624 bytes。對照完整原版的量化，這比 Unsloth UD-IQ1_S 三分片約 72.55 GB 小。未以裁切專家或特定 coding 的衍生版代替原版。

模型與 tokenizer 都固定到 model catalog 的 revision 與 SHA256。兩個分片、全部必要張量、offset、shape、metadata、tokenizer vocabulary／BPE merges／來源都要驗證通過。分片缺失不會只載入半個模型。

## 使用

在專案根目錄：

```powershell
.venv\Scripts\python.exe scripts\download_model.py --model qwen38-flash-next-gsq-q2
.venv\Scripts\python.exe -m layerferry --config configs\qwen38-flash-next-gpu.yaml infer --prompt "1+1=? Reply only the number." --max-tokens 4 --report reports\flash-next-support\manual-infer.json
```

網頁：執行 `start_layerferry.bat` 或 `start_qwen38_flash_next.bat`，Model ready 後開啟 `http://127.0.0.1:8083`。OpenAI base URL 為 `http://127.0.0.1:8083/v1`，model ID 為 `layerferry-qwen38-flash-next-q2`。Ctrl+C 結束服務並釋放資源。

重跑實際模型／API smoke test：

```powershell
.venv\Scripts\python.exe scripts\validate_flash_model.py
```

結果存於 `reports/flash-next-support/real-model.json`，測試完成後自動卸載。`--case greeting` 可只重測中文 SSE；每份 JSON 會記錄 cases_selected。此輪算術結果在首次實測、中文結果在修正 Windows UTF-8 輸出後的重測，彙整與原始收據見 `reports/flash-next-support/REPORT.md`。程式通過與模型回答通過分開記錄；短回答不能代表完整品質評估或可用的高效長 context。

## 記憶體與運算

LayerFerry 自己的 Torch forward 執行 Gated Residual、GDN、gated QSA、PLE、路由專家及共享專家。專家以 Q2_0 immutable packed RAM 保存，GPU 僅快取限定容量的 packed 專家。N-gram 表由唯讀 mapping 按需讀取 16 列，不展開整張表。其餘常駐權重約 18.43 GiB（FP32），不是下載 FP32 模型；來源權重仍是混合量化。工作區、GDN recurrent state、PLE history、KV 與 indexer cache 都納入預算。卸載會關閉查表 mapping。

FP32 是目前的正確性參考路徑。Prefill 逐 token 推進，確保不同 chunk 和 decode 狀態一致；此輪未做 kernel 或吞吐優化。512 context 是初始測試設定，現有 runtime 上限 4096；原模型 metadata 原生 262144 並不表示已驗證 256K 推理。

文字、非思考、單一 active request。CPU Q2_0 hybrid、MTP、DFlash、vision、多 GPU 尚未啟用。`qwen4exp` 目前只接受已實作的 routed expert encodings；其他 GGUF／IQ3_S 配方仍需要另外加入對應後端，不能由副檔名判定相容。

## 驗證依據

Q2_0 CPU／CUDA 對照 scalar byte oracle；N-gram 使用獨立公開向量；HC、GDN、convolution、partial RoPE 對照數學參考；完整小型 GGUF forward 驗證跨 GDN／PLE／QSA 的 chunk 一致性、取消與清理；Flash-Next 載入及共用 runtime／API Python 回歸。實際模型的下載雜湊、推理回答、API／SSE、耗時與記憶體結果以本機 report 為準。

第一版的無參數安裝、下載、CLI、一般啟動和 `validate_model.py` 都使用此模型。舊模型已退出支援；[第一版範圍](FLASH-NEXT-V1.md) 記錄本次驗收。
