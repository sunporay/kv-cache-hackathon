# KVzap-Linear 20% + K3V2 codec

上傳 `compress.py` 和 `assets.pt` 兩個檔案。`assets.pt` 跟 `kvzap_linear_int4` 的是同一份（NVIDIA KVzap-Linear 預測器）。

## 方法

選 token 的方式跟 `kvzap_linear_int4` 一樣，都是用 KVzap-Linear 預測重要度，差別在保留比例和 codec。

| 項目 | 設定 |
| --- | --- |
| 選 token | 用 KVzap-Linear 預測重要度，全部層、全部 head 一起取 top-k（各 head 保留數量可以不同，用 mask 補齊） |
| 保留比例 | 20%（含開頭 16 個 sink 和最近 128 個 token） |
| K | 3-bit min-max，每個 channel 沿 token 方向每 128 個一組 |
| V | 2-bit，量化等級照常態分布設計（Lloyd-Max），每個 token 128 個 channel 一組 |
| 最近 128 個 token | K、V 都用 4-bit |
| 其他 | 量化前先做 Hadamard 旋轉；scale/offset 存 fp16；bit packing 後再用 zlib 壓縮 |

## 結果

| 版本 | 保留比例 | 本機 | 官方 |
| --- | ---: | --- | --- |
| kvzap_linear_int4（原本） | 25% | 11.17×／100.34 | 11.36×／99.85 |
| kvzap_v2（K4V2） | 12.5% | 39.88×／97.16 | 39.28×／85.62 ❌ |
| kvzap_v2（K4V2） | 25% | 20.47×／101.25 | 20.05×／99.85 |
| **本版（K3V2）** | **20%** | **30.64×／101.12** | 29.92×／99.87|

本機用 RULER 13 個任務、105 題（4k／8k／16k）。

本機的 Performance 偏樂觀：12.5% 那版本機 97，官方只有 85，所以本機分數只能拿來排序，不能直接當成官方分數。

## 結論 
我只有從 kvzap 去嘗試做優化而已，還沒試過其他種方法，前兩名那種表現我猜是完全不同的方法做出來的，想衝榜的話可以多嘗試看看。
