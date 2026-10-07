---
title: "LayerFerry 模型資料目錄"
documentType: "Reference"
version: "V0.2"
createdDate: "2026-10-07"
lastUpdated: "2026-10-07"
status: "第一版已實作"
author: "Codex"
---

# 模型專屬目錄

第一版依使用者要求以 GGUF 為輸入。每個基礎模型有獨立的 `models/<基礎模型發布者>/<模型名稱>/`，量化版本再依量化發布者／量化標籤分開，避免把官方 checkpoint 和第三方 GGUF 來源混淆。

目前目錄如下，均尚無權重或生成的 manifest：

```text
models/
  allenai/
    OLMoE-1B-7B-0924-Instruct/
      checkpoint/             可選官方原始權重，第一版不要求下載
      prepared/               GGUF 來源 manifest／專家 tensor 索引
      quantized/
        bartowski/
          Q4_K_M/             第一版候選 GGUF，資料夾已建立
```

部署 model alias 仍由 configs 指定，不直接由資料夾名稱決定。未確認 revision 的手動下載不可自行填入假的來源 SHA。

## 第一版候選模型

基礎模型是 `allenai/OLMoE-1B-7B-0924-Instruct`；量化來源是 `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF`。此第三方模型卡說明使用 llama.cpp b3772 和 imatrix。第一版建議檔案：

[OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/blob/main/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf)

發布頁標示 4.21 GB、單一檔案。這是檔案大小，不代表整個程序用量；非專家展開、KV、工作區和快取另算。[量化模型卡](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF)

手動下載後放入：

```text
C:\Users\win10\Desktop\LayerFerry\models\allenai\OLMoE-1B-7B-0924-Instruct\quantized\bartowski\Q4_K_M\
  OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
```

目前只查證候選檔案存在，沒有下載或測試。GGUF 通常包含模型 metadata 和 tokenizer 資料；實際檔案的必要欄位、token IDs、special tokens 與 chat template 須在階段 A 檢查。若缺少模板或 tokenizer 配套，再加入經驗證且記錄來源的 sidecar，不任意混用其他模型檔案。第一版執行不要求先下載三個官方 Safetensors 分片。

## 原始檔、索引與執行格式

| 項目 | 責任 |
| --- | --- |
| checkpoint | 可選官方原始權重、設定與 tokenizer；用於另行品質對照或未來自行量化 |
| quantized/bartowski/Q4_K_M | 原始 GGUF 及必要 sidecar；來源檔案不修改 |
| prepared | 檢查後的來源指紋、metadata、tensor types、expert byte slices 和 layout version |
| RAM ExpertStore | 執行時的完整 packed 專家；不把整份專家權重展開成 FP16 |
| GPU ExpertCache | 有界 packed slots；計算時在獨立且有界的 FP16 工作區展開 |

prepared 不預設再保存一整份 FP16 模型。將來若持久保存重排後 blocks，輸出識別須包含檔案 SHA256、量化類型和 layout version，來源不符不得重用。不同來源、量化類型和 revision 不混放；必要時增加 revision 子目錄並明確設定 local_path。

## 格式支援邊界

GGUF 是檔案容器；模型 adapter 和量化運算後端分別決定能否執行。第一個目標是 OLMoE Q4_K_M，並非所有 `.gguf` 都能直接使用。

Q4_K_M 是模型量化配方，不是唯一的 tensor type。初期計畫支援 F32、F16、Q4_K、Q6_K，但仍須下載後掃描全部 tensors；若檔案含其他類型，必須補齊並驗證後端或明確拒絕。不得只看檔名把所有投影當 Q4_K。

官方 `gguf` Python 套件提供讀檔及 NumPy 反量化參考；LayerFerry 另實作 GPU 反量化和專家計算。[官方 gguf 套件](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py)

## 實際設定

下列設定已實作；完整檔案在 configs/default.yaml。local_path 是單一 GGUF 檔案，路徑相對於專案根目錄解析：

```yaml
model:
  id: layerferry-olmoe
  source_repo: bartowski/OLMoE-1B-7B-0924-Instruct-GGUF
  local_path: models/allenai/OLMoE-1B-7B-0924-Instruct/quantized/bartowski/Q4_K_M/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
  prepared_dir: models/allenai/OLMoE-1B-7B-0924-Instruct/prepared
  revision: 7448e4317d367a3d6838fe367fe996758da6fc6e
  weight_format: gguf
  quantization_label: Q4_K_M
  adapter: olmoe
  compute_dtype: float16
expert_cache:
  storage: packed
  capacity_gib: 2
```

manifest 同時保存基礎模型 ID 與實際 GGUF repo／revision、本機 SHA256、檔案大小、metadata、tensor 的 type／shape／offset／bytes，以及 tokenizer／template 來源。發布頁聲稱的 hash 和實際驗證結果分開保存；手動下載但缺少可信 revision 時，標記來源未確認。

GPU ModelIdentity 還包含 layout version、量化資訊與 compute dtype；切換模型或轉換版本不可沿用舊 slot。

## 程式和資料的差別

- 根目錄 `models/` 放下載模型資料，已被 .gitignore 排除。
- `src/layerferry/models/` 放模型適配程式。
- `src/layerferry/weights/` 放 GGUF loader 和 RAM store。
- `src/layerferry/backends/` 放量化運算後端。
- `configs/` 放部署與執行設定，`reports/` 放 benchmark 產物。

## 變更記錄

| 版本 | 日期 | 說明 |
| --- | --- | --- |
| V0.1 | 2026-10-07 | 建立每模型獨立的 checkpoint／prepared／quantized 目錄與 OLMoE 放置規則。 |
| V0.2 | 2026-10-07 | 改為 GGUF 優先；建立 bartowski/Q4_K_M 目錄，區分基礎模型與量化來源、packed 儲存與計算 dtype。 |
