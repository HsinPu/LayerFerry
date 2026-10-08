# 第一版模型資料目錄

第一版僅支援 Qwen3.8-Flash-Next。所有權重、tokenizer、prepared 索引、receipt 和 reports 都留本機並被 Git 忽略。

```text
models/Qwen/Qwen3.8-Flash-Next/quantized/ISTA-DASLab/Q2_0/
  Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
  Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf
  tokenizer/
  prepared/
  download-manifest.json
```

第一分片 37,623,740,192 bytes，第二分片 28,800,138,432 bytes，共 66,423,878,624 bytes。主分片 routed experts 用 owned packed RAM，非專家解碼到 GPU；第二分片 PLE 表使用唯讀 mapping，按需取列。模型全部分片 SHA256、來源 revision、tokenizer 與實際 layout 必須一致，缺任何分片會拒絕。

唯一可下載 catalog：[qwen38-flash-next-gsq-q2.json](../configs/model-catalog/qwen38-flash-next-gsq-q2.json)。預設 `scripts/download_model.py` 下載此模型；可用 `--model qwen38-flash-next-gsq-q2` 明確指定。工具不查遠端 main，不以相同檔案大小冒充 hash 驗證。每個 tokenizer 資產固定 revision／hash，全部通過才寫完整 receipt。

Loader 驗證 complete shard set、split metadata、tensor 名稱／shape／type、對齊／範圍／重疊；模型 alias 由 profile 指定，不能只改 architecture 或 filename 強行載入。

先前 OLMoE／Qwen3 下載檔和 receipt 保留，不能由第一版 runtime 載入；旧 catalog／profile 也保留為歷史記錄，下载工具和設定驗證明確拒絕。模型範圍、設定和實測限制見 [README](../README.md) 與 [FLASH-NEXT.md](FLASH-NEXT.md)。
