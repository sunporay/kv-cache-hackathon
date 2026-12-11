# RestoreKV+ 12.5% + K3V2 codec

上傳 `compress.py` 和 `assets.pt` 兩個檔案。`assets.pt` 是 RestoreKV 作者公開的 Qwen3-8B 權重（[higokri/RestoreKV-Qwen3-8B_plus](https://huggingface.co/higokri/RestoreKV-Qwen3-8B_plus)），裡面有 8 個 restore embedding 和一組 rank 8 的 LoRA，共 41.8 MiB。授權是 CC BY-NC 4.0，不能商用。

## 方法

選 token 的方式跟 `kvzip_plus_int4` 一樣，都是用 KVzip+ 算重要度（讓模型把 prompt 重念一遍，看每個 KV 被用到多少）。差別是多了 RestoreKV（[論文](https://arxiv.org/abs/2608.01247)）的 8 個 restore token，codec 換成 `kvzap_v2_k20_k3` 的 K3V2。KVzip+ 和 restore 的程式改寫自 NVIDIA 的 kvpress。

| 項目 | 設定 |
| --- | --- |
| 選 token | 用 KVzip+ 算重要度，全部層、全部 head 一起取 top-k（各 head 保留數量可以不同，用 mask 補齊） |
| restore token | 丟掉 token 之前，把 8 個訓練好的 restore embedding 接在 prompt 後面，加上 LoRA 跑一次模型。這 8 個 token 看得到完整的 cache，它們的 K、V 會跟保留的 token 一起存 |
| 保留比例 | 12.5%（含開頭 16 個 sink、最近 128 個 token 和 8 個 restore token） |
| 位置 | 還原後的 cache 寬度剛好是 prompt 長度 T。所有 key 先往回轉 8 個位置，所以從位置 T 開始生成時，相對位置跟論文從 T+8 開始一樣 |
| K | 3-bit min-max，每個 channel 沿 token 方向每 128 個一組 |
| V | 2-bit，量化等級照常態分布設計（Lloyd-Max），每個 token 128 個 channel 一組 |
| 最近 128 個 token、restore token | K、V 都用 4-bit |
| 其他 | 量化前先做 Hadamard 旋轉；scale/offset 存 fp16；bit packing 後再用 zlib 壓縮 |

## 結果

| 版本 | 保留比例 | 本機 | 官方 |
| --- | ---: | --- | --- |
| kvzap_v2（對照） | 20% | 28.80×／98.30 | 29.92×／99.87 |
| KVzip+（不加 restore） | 20% | 28.68×／100.00 | 未提交 |
| RestoreKV+ | 20% | 28.29×／100.00 | 未提交 |
| kvzap_v2（對照） | 12.5% | 43.57×／95.32 | 未提交 |
| KVzip+（不加 restore） | 12.5% | 43.24×／96.17 | 未提交 |
| **本版（RestoreKV+）** | **12.5%** | **42.36×／97.87** | 46.21×／83.62 ❌ |

表裡全部用 K3V2 codec。本機用 RULER（4k 設定）13 個任務、每個任務 1 題，共 13 題，長度 2,637～5,170 tokens，比官方的 4k～16k 短。這 13 題跟 `kvzap_v2_k20_k3` 的 105 題不是同一組，表裡的 kvzap_v2 是在這 13 題上重跑的，方便對照。

倍率和 Performance 照官方的方式算（各題加總後再相除）。未壓縮時這 13 題平均 90.4 分。

本機的 Performance 偏樂觀。這版本機 97.87，官方只有 83.62，沒過官方 95 分的及格門檻。`kvzap_v2_k20_k3` 的 K4V2 12.5% 也一樣，本機 97.16，官方只有 85.62。另外，本機的第一個答案 token 是用完整 cache 算的。`eval/eval_ruler_colab.py` 會把 prompt 最後一個 token 留到還原後才餵，第一個答案 token 也由壓縮後的 cache 算，官方很可能也是這樣。

## 結論

- 12.5% 在官方掉很多。這版官方 83.62，沒過 95 分的門檻，跟 kvzap_v2 K4V2 12.5% 的 85.62 差不多。本機這 13 題看不出這個落差，所以不能用本機的 12.5% 分數決定要不要交。
- restore 在 12.5% 幫助很小。跟不加 restore 比，只有 1 題分數不同（cwe 從 80 分變 100 分），答案跟未壓縮時完全一樣的都是 8 題。拿未壓縮時的答案逐 token 比對，加 restore 有 3 題變差，沒有一題變好。
- 壓到 6.25% 時才看得出 restore 有用。答案跟未壓縮時完全一樣的從 5 題變 7 題，逐 token 比對有 6 題變好，沒有一題變差。6.25% 沒有算 RULER 分數。
- 用 kvzap_v2 選 token 再加 restore（把這版的重要度換成 kvzap_v2 的分數，沒有做成資料夾），12.5% 本機是 100.00。但逐 token 比對是 2 題變好、2 題變差，題目又少，不能確定是 restore 的功勞。
- 還沒用 `eval/ruler_eval100.jsonl` 重測。
