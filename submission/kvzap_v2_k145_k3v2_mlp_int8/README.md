# KVzap-MLP 14.5% + K3V2 codec

上傳 [compress.py](compress.py) 和 [assets.pt](assets.pt) 兩個檔案。`assets.pt` 為 NVIDIA KVzap-MLP 預測器的 INT8 版本，大小 72.303 MiB。

## 方法與參數

用 KVzap-MLP 預測每個 token 的重要度，跨所有層與 head 做 global top-k，再將保留的 KV 量化、打包。各 head 的保留數量可以不同。本版使用普通 MLP，沒有 WSP、Hybrid 或 Span 融合。

| 項目 | 設定 |
| --- | --- |
| 模型／預測器 | Qwen3-8B；每層一個 MLP（4096 → 512 → 8，GELU），兩層權重矩陣以 INT8 儲存，本機以 BF16 計算 |
| 保留比例 | `keep_ratio=0.145`，總預算包含開頭 16 個 sink 與最近 128 個 token |
| 歷史 K | 3-bit min-max，每個 channel 沿 token 方向每 128 個一組 |
| 歷史 V | 2-bit Gaussian Lloyd-Max，每個 token 沿 channel 方向每 128 個一組 |
| 最近 128 個 token | K、V 都用 4-bit |
| 打包 | Hadamard 旋轉、FP16 scale/offset、bit packing，再用 zlib level 9 壓縮 |

## 測試與提交結果

| 評測 | 題數 | 壓縮倍率 | Performance（競賽公式） |
| --- | ---: | ---: | ---: |
| 本機開發集 | 100 | 42.188× | 99.208 |
| 本機獨立驗證集 | 100 | 42.347× | 99.137 |
| **最終官方提交** | — | **40.66×** | **95.98** |
