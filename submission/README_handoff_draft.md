# KV Cache 壓縮黑客松：交接說明

## 方法挑選參考：KVPress Leaderboard

挑選方法時參考 NVIDIA 的 [KVPress Leaderboard](https://huggingface.co/spaces/nvidia/kvpress-leaderboard)（Qwen3-8B、RULER 4k）。
下圖橫軸是「移除的 KV 比例」，縱軸是 RULER 分數，虛線是不壓縮：

![KVPress Leaderboard：Qwen3-8B、RULER 4k](figures/kvpress_leaderboard_ruler4k_qwen3-8b.png)

***我挑選snap的目的是簡單跑得快可以快速驗證這個Leaderboard是不是可以轉移到這次競賽，目前看起來可以，SnapKV也爛的可以，然後圖上的三個方法是我提交的三個方法，還有很多方法值得嘗試***


## 提交


***本機是我自己從RULER裡面挑100題來驗證方法，官方就是提交的分數***

| 方法 | 保留比例 | 本機 | 官方 |
| --- | ---: | --- | --- |
| SnapKV 類＋INT4 | 50% | 沒測爛東西幹 | **6.038×／29.89** |
| KVzap-Linear＋INT4 | 25% | 11.320×／99.86 | 99.85 |
| KVzip+＋INT4 | 50% | 6.009×／100.43 | 100 |


## 本機驗證資料說明

使用 NVIDIA RULER 全部 **13 個任務、固定 100 題**，以相同題目比較所有方法與保留比例。
資料來自固定版本的 RULER 生成器，包含合成檢索、變數追蹤、詞頻統計，以及 SQuAD／HotpotQA 問答。
這是已用來比較及選擇方法的開發驗證集，不是官方測資，也不是未使用過的獨立測試集。

| 任務 | 約 4k | 約 8k | 約 16k | 合計 |
| --- | ---: | ---: | ---: | ---: |
| niah_single_1 | 3 | 3 | 2 | 8 |
| niah_single_2 | 3 | 2 | 3 | 8 |
| niah_single_3 | 2 | 3 | 3 | 8 |
| niah_multikey_1 | 3 | 3 | 2 | 8 |
| niah_multikey_2 | 3 | 2 | 3 | 8 |
| niah_multikey_3 | 2 | 3 | 3 | 8 |
| niah_multivalue | 3 | 3 | 2 | 8 |
| niah_multiquery | 3 | 2 | 3 | 8 |
| vt | 2 | 3 | 3 | 8 |
| cwe | 3 | 2 | 2 | 7 |
| fwe | 2 | 3 | 2 | 7 |
| qa_1 | 2 | 2 | 3 | 7 |
| qa_2 | 3 | 2 | 2 | 7 |
| **合計** | **34** | **33** | **33** | **100** |

- 實際輸入長度為 **4,232–16,384 tokens**，使用 Qwen3 chat template、`enable_thinking=False`，不裁切輸入。
- 生成器 revision：`db43f92ff634bbce1c33d1fb15858aec4bba509a`，基礎 seed 為 42；每題另記錄 seed、來源索引及任務。
- 固定資料目前位於專案根目錄下的 `data/ruler_all13/eval100.jsonl`，約 3.45 MiB，包含 prompt 與標準答案。
- 同目錄的 `manifest.json` 記錄生成配置與來源，`validation.json` 記錄資料檢查。
- **只下載目前的 `submission/` 不會取得驗證集與評分程式。** 交接資料時須另外附上這份固定 JSONL 與上述紀錄，不能以重新抽樣的 100 題取代。

固定 JSONL 的 SHA-256：

```text
5563e5d4fcad46738d17e0e60c8c12df5276d264d7863c58a4a58d3be3bb4821
```

## 本機驗證結果

四種方法都使用相同的 INT4 codec。只比較 **50%、25%**，共完成 **800 組壓縮回答**；
12.5%、6.25% 已依時間考量停止，不列入本次結果。

![本機四方法：壓縮倍率與 Performance](figures/local_four_methods_compression_vs_performance.png)

| 方法 | 保留比例 | 序列化倍率 | 相對 Performance | 平均壓縮秒數（P95） |
| --- | ---: | ---: | ---: | ---: |
| KVzap-Linear（固定預算）+ INT4 | 50% | 6.009× | 100.22 | 0.54（0.80） |
| KVzap-Linear（固定預算）+ INT4 | 25% | 11.320× | 99.86 | 0.45（0.63） |
| AdaKV + SnapKV + INT4 | 50% | 6.009× | 97.94 | 0.69（1.03） |
| AdaKV + SnapKV + INT4 | 25% | 11.325× | 89.02 | 0.62（0.91） |
| AdaKV + DropKV + INT4 | 50% | 6.009× | 100.33 | 0.91（1.36） |
| AdaKV + DropKV + INT4 | 25% | 11.325× | 97.97 | 0.84（1.25） |
| KVzip+ + INT4 | 50% | 6.009× | 100.43 | 16.36（31.22） |
| KVzip+ + INT4 | 25% | 11.322× | 99.78 | 16.25（31.03） |

相對 Performance = 100 × 壓縮各題得分總和／未壓縮各題得分總和，未壓縮參考的絕對得分為 92.10。
部分相對分數超過 100，是因為壓縮後少數題目的得分反而提高。
壓縮倍率為原始 BF16 KV bytes 總和除以實際 `torch.save` bytes 總和。



## 結論

***因為目前只有POC各個方法的原始效果，沒有額外加入什麼進階調整，所以沒有把詳細的細節寫入，我如果叫AI寫細節這裡會一堆AI垃圾，所以想說給你們把submission裡面的compress.py丟給AI應該會更乾淨。***
