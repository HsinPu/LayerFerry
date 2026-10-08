> 歷史記錄：本文件保存先前 OLMoE／Qwen3／CPU 的設計或交付證據。第一版目前僅支援 Qwen3.8-Flash-Next；舊模型與 CPU hybrid 未啟用。現行範圍見 [README](../README.md) 與 [第一版驗收](FLASH-NEXT-V1.md)。

# Qwen3 MoE 實作與測試報告

Qwen3-30B-A3B 官方 Q4_K_M 已完成 adapter、GGUF / tokenizer / 容量規則、GPU 推理、CPU 混合分派與既有服務整合。原 OLMoE 保留並通過真實推理回歸。本次完成核准規劃的 A–F；沒有進行速度優化、commit 或 push。

## 啟動與預設

- GPU-only：根目錄 `start_qwen3_moe.bat`，設定 `configs/qwen3-moe-gpu.yaml`。
- Native CPU 混合：`start_qwen3_moe_cpu.bat`，設定 `configs/qwen3-moe-hybrid.yaml`。本機 DLL 已可用；新環境先建置 optional CPU backend。
- 兩者擇一啟動，入口 http://127.0.0.1:8082/，OpenAI base URL http://127.0.0.1:8082/v1，model ID `layerferry-qwen3-30b-a3b`。
- 預設 context 2048、packed GPU expert cache 2 GiB、prefill chunk 128、非思考模板。載入約 2–3 分鐘，Model ready 後可送出請求；終端 Ctrl+C 卸載。
- CPU profile 僅在 B1 Decode 分派 miss，native threads 8、固定 CPU miss fraction 0.5、overlap 關閉；Prefill 使用 GPU。這些設定已驗證數值，尚未判定最優速度。
- Sampling 預設 0.6 / 0.95 / 20、max_tokens 256；本次固定推理測試使用 temperature 0、top_k 0、seed 42、短输出上限。

## 改動與模型邊界

`models/adapters/` 封裝 registry、GGUF shape schema、tokenizer 資產與特殊 token、chat template、能力與模型工廠。Engine 使用模型的 `create_state`，shared KV / RoPE / RMSNorm 與 expert merge 從 OLMoE 抽出；未知架構或設定 / GGUF 不一致會失敗。重載會重新讀取目前 adapter、model ID 與 device。

Qwen model 實作投影後逐 head Q/K RMSNorm、GQA、RoPE、normalized top-k、共用 GPU / CPU expert dispatcher 及逐請求 KV。head_dim 明確為 128，不能由 hidden / heads 推導成 64；expert width 為 768。MemoryPlan 計入 KV 成長、expanded GQA、attention / logits、CPU / pinned buffers 與安全餘量。

OLMoE 沿用原模板與不重新正規化的 top-k。Qwen budget 和生成共用 `enable_thinking=False`，驗證官方 tokenizer 與 GGUF token / merges / padding / EOS；官方不存在的 special_tokens_map.json 不列為 Qwen 必要資產。

## 完整模型與容量

| 項目 | 本次驗證 |
|---|---|
| 來源 | Qwen/Qwen3-30B-A3B-GGUF，revision `e4d4bafdfb96a411a163846265362aceb0b9c63a` |
| 檔案 | 18,556,685,824 bytes（17.28 GiB），整檔 SHA256 實際通過 |
| SHA256 | `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5` |
| 架構 | qwen3moe；48 層、128 experts / top-8、hidden 2048、32 query heads / 4 KV heads、head_dim 128 |
| 實際 tensor types | F32、Q4_K、Q6_K；loader 另支援 F16 |
| RAM packed experts | 6144 個，16.35 GiB；不持久保存整份 dense experts |
| 採樣程序 RSS 峰值 | 35.45 GiB，包含載入映射、複製與框架 |
| 短請求 GPU allocated 峰值 | 4.84 GiB；allocated 與 reserved 分別記錄於原始 JSON |
| context 2048 的 FP16 KV 主體預算 | 192 MiB；其他暫存另計 |

GGUF、tokenizer、prepared、download manifest 位於 `models/Qwen/Qwen3-30B-A3B/quantized/Qwen/Q4_K_M/`。固定下載目錄與各個 sidecar SHA256 在 `configs/model-catalog/qwen3-30b-a3b-q4km.json`；tokenizer revision 為 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`。

## GPU 與獨立對照

| 案例 | 輸出 | prompt / completion tokens | 總時間 |
|---|---|---|---|
| 英文，max_tokens 16 | Paris. | 33 / 3 | 42.79 s |
| 繁體中文，max_tokens 16 | 法國的首都是巴黎。 | 34 / 8 | 59.28 s |

completion 計數包含 EOS。GPU cache 0 / 0.5 / 2 GiB 短生成一致；4096 context 設定的短請求成功。實際 16-token 分段 Prefill 的回覆也與完整 Prefill 一致。

英文短請求 Prefill 為 0.971 tokens/s；Decode 指標為 0.227 forward steps/s，分母為 2 個後續 Decode forwards，不把第一個 Prefill 產生的 token 納入。這些是原型診斷數字，尚未作負載、品質或速度排名。

獨立 llama.cpp 使用相同 GGUF、相同非思考模板和 greedy 限制，33 個 prompt token 完全一致；回答文字與重新編碼的输出 token 一致。原始 CLI stdout 保留；比較工具僅移除 CLI 結束顯示標記與介面換行，原因與固定版本原始碼連結見 `llama-reference.json`。llama.cpp 僅用於驗證，未加入 runtime。

## CPU 數值驗證

48 層固定 hidden / expert IDs / routing weights 比對全部通過。Native vs GPU 最大 relative L2 為 0.02709109，低於預先門檻 0.05；native 亦與獨立 Q8 activation NumPy oracle 比對。route 保留、finite / shape 相同及 scratch 上限均通過。

完整模型使用知識、算術與程式三題，每題固定 4 個位置；共用 GPU Prefill 的第一個位置排除，每個候選比較 9 個 CPU 影響的 Decode 位置。GPU-only 為 0 CPU baseline，候選涵蓋 0.5 / 1 miss fraction 與 overlap 關閉 / 開啟，decode 起點清 cache，後續可暖 cache。

預先門檻：mean NLL delta ≤ 0.05、mean KL ≤ 0.01、top-1 agreement ≥ 95%，均未放寬。

| Profile | mean NLL delta | mean KL | top-1 一致率 | 實際 CPU finished groups |
|---|---:|---:|---:|---:|
| reference-cache0 | -1.1701738e-07 | 2.4811928e-09 | 100% | 3456 |
| native8-sync | 0.00096880618 | 7.0298524e-05 | 100% | 1385 |
| native8-overlap | 0.00096880618 | 7.0298524e-05 | 100% | 1385 |
| native8-cache0 | 0.00018046286 | 3.2826981e-06 | 100% | 3456 |

這是短 teacher-forced 數值 gate，不能外推為整體模型品質。Overlap 在此驗證正確性與有效設定，尚未用 device trace 宣告速度增益。

## 服務、網頁與回歸

- 真實 OpenAI SDK / HTTP：8 項全部通過，涵蓋 models / health / About / metrics、非串流、raw SSE、SDK SSE、usage / DONE、預算不提交生成、context HTTP400、斷線取消及下一次請求。
- 真實 Chrome 網頁：8 項全部通過，包含草稿跨 Chat / Monitor / About、精確 token 預算、真實串流、保存與重載、CPU 分工與設定、無頁面錯誤。
- 最終後端：379 passed；有一個既有 Starlette/httpx 棄用提示。
- 前端：117 passed，TypeScript / Vite 建置成功；既有 UI 回歸 33 checks passed。
- OLMoE 真實載入與短推理回歸成功。
- 臨時 8083 服務已停止，Engine 狀態 Unloaded；正式服務由啟動檔手動開啟。

## 可重現命令與證據

在專案根目錄執行。首次環境 setup 預設仍下載 OLMoE，新 Qwen 另指定 catalog：

```powershell
.\.venv\Scripts\python.exe scripts\download_model.py --model qwen3-30b-a3b-q4km
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe scripts\validate_qwen3_model.py
.\.venv\Scripts\python.exe scripts\validate_cpu_routes.py --config configs\qwen3-moe-hybrid.yaml --output reports\qwen3-support\cpu-fixed-routes.json
.\.venv\Scripts\python.exe scripts\validate_cpu_model.py --config configs\qwen3-moe-hybrid.yaml --profiles reference-cache0 native8-sync native8-overlap native8-cache0 --positions 4 --cases knowledge arithmetic code --output reports\qwen3-support\cpu-model-quality.json
.\.venv\Scripts\python.exe scripts\validate_reference.py --source reports\qwen3-support\english-16.json --output reports\qwen3-support\llama-reference.json --gpu-layers 0 --threads 8 --timeout 600
.\.venv\Scripts\python.exe scripts\validate_qwen3_serving.py --port 8083 --timeout 900
```

所有完整 JSON / logs 位於 `reports/qwen3-support/`；包含 `gpu-model-validation.json`、`english-16.json`、`chinese-16.json`、`cpu-fixed-routes.json`、`cpu-model-quality.json`、`llama-reference.json`、`serving-validation.json`、`live-api.json`、`live-ui.json` 及 `olmoe-regression.json`。模型、報告、二進位與虛擬環境持續由 .gitignore 排除。

## 已確認範圍與後續

目前提供 olmoe / qwen3moe 的文字 chat 與 streaming、單 GPU、一個執行中請求及有界等待佇列。4096 只完成設定與短請求，完整 4096-token 長 Prefill 尚未測；GGUF 宣告的 40960 不是本輪已開啟長度。

本輪沒有速度優化、廣泛品質評測或 BF16 對照。Flash-Next、其餘 GGUF 架構 / 量化、MTP、DFlash、多 GPU、長 context / scaled RoPE、思考強度與 tools / Responses / vision 需要後續實作。權重 metadata 的 GPTQ 註記也不代表等同原始 BF16 品質。

環境：Python 3.12.10、PyTorch 2.6.0+cu124、CUDA 12.4、Transformers 4.51.3、gguf 0.19.0；此卡回報 RTX 2080 Ti 22 GiB，主機 RAM 約 127.9 GiB。平台、CPU topology、版本及每次有效設定保存在原始報告。程式版本保持 0.2.4。
