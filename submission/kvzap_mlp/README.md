# KVzap-MLP 15% + K3V2 codec

上傳 `compress.py` 和 `assets.pt` 兩個檔案。`assets.pt` 是 NVIDIA KVzap-MLP 預測器（`nvidia/KVzap-mlp-Qwen3-8B`）轉成 int8 的版本，74.89 MiB。

## 方法

codec 跟 `kvzap_v2_k20_k3` 完全一樣，差別在預測器從 KVzap-Linear 換成 KVzap-MLP，保留比例從 20% 改成 15%。

| 項目 | 設定 |
| --- | --- |
| 選 token | 用 KVzap-MLP 預測重要度，全部層、全部 head 一起取 top-k（各 head 保留數量可以不同，用 mask 補齊） |
| 預測器 | 每層一個兩層 MLP（4096 → 512 → 8，中間用 GELU），輸入是每層 attention 前的 hidden state |
| 預測器權重 | 第一層存 int8，每 128 個輸入 channel 一個 fp32 scale；其他權重存 fp32；計算都用 fp32 |
| 保留比例 | 15%（含開頭 16 個 sink 和最近 128 個 token） |
| K | 3-bit min-max，每個 channel 沿 token 方向每 128 個一組 |
| V | 2-bit，量化等級照常態分布設計（Lloyd-Max），每個 token 128 個 channel 一組 |
| 最近 128 個 token | K、V 都用 4-bit |
| 其他 | 量化前先做 Hadamard 旋轉；scale/offset 存 fp16；bit packing 後再用 zlib 壓縮 |

## 結果

| 版本 | 保留比例 | 本機 | 官方 |
| --- | ---: | --- | --- |
| kvzap_v2_k20_k3（Linear） | 20% | 31.04×／98.48 | 29.92×／99.87 |
| kvzap_mlp | 20% | 31.17×／97.90 | — |
| kvzap_v2_k20_k3（Linear） | 12.5% | 48.31×／97.78 | — |
| kvzap_mlp | 12.5% | 48.50×／96.36 | — |
| **本版** | **15%** | **約 41×（推算）／沒測** | 93.75 |

本機用 Colab 跑 `eval/ruler_eval100.jsonl` 全部 100 題（Linear 20% 是前一輪跑的，資料和評測腳本相同）。15% 的壓縮率是用每題 20% 和 12.5% 的壓縮後大小內插出來的。Colab 上單題最久 38.7 秒（限制 60 秒）。

20% 時 MLP 和 Linear 錯的題目完全一樣（fwe_8k_0、qa_1_16k_0、qa_1_8k_0、fwe_4k_1、fwe_8k_1），扣的分數也一樣。Performance 差 0.6 只是因為 cwe、vt 這兩種本來就不穩的題目，Linear 碰巧多答對一點。12.5% 時 MLP 錯 10 題、Linear 錯 6 題，MLP 多錯的主要是 cwe_8k_0、cwe_8k_1（從 60 分掉到 20 分、10 分）和 fwe_8k_2。

int8 權重在真的 Qwen3-8B hidden state 上檢查過，選出來的 token 跟原本 fp32 權重重疊 99.79–99.85%。

## 結論
本機 100 題裡 MLP 沒有比 Linear 好：20% 時兩個一樣，12.5% 時 MLP 還差一點（96.36 對 97.78）。KVPress 排行榜上 MLP 明顯比 Linear 好的趨勢，在我們的測資上沒有出現。選 15% 是因為本機看不出官方在低比例的掉分（Linear 12.5% 本機 97.78，官方 K4V2 12.5% 只有 85.62），所以取 20% 和 12.5% 的中間。官方結果出來後再補到表格。
