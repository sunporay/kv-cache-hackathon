# KVzap-MLP Hybrid + recent64 + K3V2 codec（S5）

上傳 [compress.py](compress.py) 和 [assets.pt](assets.pt) 兩個檔案。`assets.pt` 為 NVIDIA KVzap-MLP 預測器的 INT8 版本，大小 72.303 MiB。

## 方法與參數

用 KVzap-MLP 預測 token 重要度，再融合尾端 query 的 attention，跨所有層與 head 做 global top-k。本版把保護的 recent token 從 128 減為 64，將省下的容量回補歷史 KV；使用普通 MLP，沒有 WSP。

| 項目 | 設定 |
| --- | --- |
| 模型／預測器 | Qwen3-8B；每層一個 MLP（4096 → 512 → 8，GELU），兩層權重矩陣以 INT8 儲存，本機以 BF16 計算 |
| Hybrid | 最後 64 個 query，`alpha=0.1`、`cap=8`、pooling window=5 |
| 保留預算 | 以原 10% Hybrid／recent128 的序列化大小為上限，實際保留率依每題 bytes 調整 |
| 保護 token | 開頭 16 個 sink＋最近 64 個 token，包含在總保留預算內 |
| 歷史 K | 3-bit min-max，每個 channel 沿 token 方向每 128 個一組 |
| 歷史 V | 2-bit Gaussian Lloyd-Max，每個 token 沿 channel 方向每 128 個一組 |
| 最近 64 個 token | K、V 都用 4-bit |
| 打包 | Hadamard 旋轉、FP16 scale/offset、bit packing，再用 zlib level 9 壓縮 |

提交版會用當次收到的 KV 計算基準封包大小，再搜尋回補量，最多 8 次 packing；不依賴本機實驗檔案。

## 測試與提交結果

| 評測 | 題數 | 壓縮倍率 | Performance（競賽公式） |
| --- | ---: | ---: | ---: |
| 本機舊 Hybrid 基準（recent128） | 100 | 59.476× | 97.552 |
| **本版 S5（recent64＋回補歷史 KV）** | **100** | **59.618×** | **98.254** |
| **官方提交** | — | 待補 | **77.45** |
