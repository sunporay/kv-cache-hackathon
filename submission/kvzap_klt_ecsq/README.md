# KVzap-MLP 16% + Weighted-KLT Bitplane-ECSQ（Route 1 v1）

上傳 [compress.py](compress.py) 和 [assets.pt](assets.pt) 兩個檔案。`assets.pt`（schema `kvzap-klt-assets-v1`，大小 **90.73 MiB**，≤ 100 MiB）包含原本的 NVIDIA KVzap-MLP INT8 預測器（72.30 MiB），加上在測試集完全獨立的通用語料上校準好的 Q 加權 Pre-RoPE Key KLT 基底（9.00 MiB）、`W_o` 加權 Value KLT 解碼矩陣（9.00 MiB），以及平均值、標準差與 RoPE `inv_freq`（約 0.43 MiB）。

## 方法與參數

沿用 `kvzap_v2_k145_k3v2_mlp_int8` 的 KVzap-MLP 預測器做全層跨 head global top-k 選 token，但將原本的 Hadamard + K3V2 編碼器整個替換為**逆 RoPE 加權 KLT + 2-Tier 重要性分層 ECSQ + 變異數分桶位元平面無損編碼**，在不犧牲保留 token 數量的前提下，把每個保留 token 的體積壓縮近 2 倍。

| 項目 | 設定 |
| --- | --- |
| 模型／預測器 | Qwen3-8B；KVzap-MLP（4096 → 512 → 8，GELU），`state_dict` 與 `kvzap_v2_k145_k3v2_mlp_int8` 相同 |
| 保留比例 | `keep_ratio=0.16`（含開頭 16 個 sink 與最近 128 個 token），高於先前貼邊的 14.5% |
| Attention Sink 保護 | `exact_sinks=4`：前 4 個 token 的 post-RoPE K、V 直接以無損 BF16 + zlib 保存；第 4–15 個進 Tier-1 |
| Key 轉換與量化 | 先以 `inv_freq` 逆旋轉回 Pre-RoPE K，扣靜態均值後做每 head 的 **Q-RMS 加權全秩 KLT**，再統一無偏量化 `round(z / delta)`；解壓時再乘回正向 RoPE |
| Value 轉換與量化 | 扣靜態均值後做每 head 的 **`W_o`（`Σ W_o^T W_o`）加權全秩 KLT**；`assets.pt` 僅存 `fp16` 解碼矩陣 `v_D`，`compress()` 端動態求反矩陣（還原誤差 `2.6e-6`） |
| 2-Tier 分層步長 | 全局前 `tier1_frac=0.35` 高分前綴 token：`k_delta_hi=0.16, v_delta_hi=0.095`（`dV/dK=0.594`）；其餘 65% 安全網 token：`k_delta_lo=0.23, v_delta_lo=0.145`（`dV/dK=0.630`） |
| 最近 128 個 token | 全數採用高精步長 `k_delta_rec=0.10, v_delta_rec=0.06`（仍比原版 4-bit 省一半以上） |
| 通道截斷與無損打包 | 靜態 `rho_cut=0.12` 略過死通道；其餘通道依 `σ/Δ` 分入 12 個靜態變異數桶，拆為 4 層一元 bitplane + 稀疏 gap 自動切換 + 未壓縮 raw sign bit + 無上限 `int16` 逸出 + `zlib(6)`；位置遮罩以 bitmask/sparse-gap 編碼（約 3 bits/token） |
| 校準語料（Section 5 合規） | 純通用測試獨立語料（WikiText-2 train + 技術文件 + 合成結構化段落 + Python stdlib，共 20,480 tokens），完全未接觸任何 RULER 或 `eval/` 測資 |

## 測試與提交結果

本機 Colab 評測使用固定 30 題分層驗證集 `eval/ruler_eval30.jsonl`（4k/8k/16k 各 10 題，與同場對照的舊冠軍 `kvzap_v2_k145_k3v2_mlp_int8` 共用同一份 `baseline_Qwen3-8B.json`）。

| 評測／設定 | 題數 | 壓縮倍率 | Performance（競賽公式） | 備註 |
| --- | ---: | ---: | ---: | --- |
| 對照組：舊冠軍 `kvzap_v2_k145_k3v2_mlp_int8` | 30 | 42.40× | 93.27 | 官方 `40.66× / 95.98` |
| 本版預設（2-tier, `k=0.16`） | 30 | 74.86× | 95.47 | 8 項 NIAH 全 100、`16k=102.45`、均時 14.4s（無 >60s） |
| 變體：2-tier, `k=0.18` | 30 | 67.18× | 94.00 | `exact 13/30` |
| 變體：2-tier, `k=0.20` | 30 | 60.98× | 94.00 | `exact 13/30` |
| 變體：2-tier, `k=0.145` | 30 | 81.95× | 95.47 | 與舊冠軍同保留率 |
| 變體：2-tier, `k=0.16, recent=64` | 30 | 76.67× | 94.00 | — |
| 變體：2-tier, `k=0.16, dK_lo=.26, dV_lo=.165` | 30 | 79.32× | 94.00 | — |
| 變體：1-tier, `k=0.16, dK=.18, dV=.11` | 30 | 69.23× | 95.10 | `cwe` 較 2-tier 高 +5% |
| 變體：1-tier, `k=0.16, dK=.16, dV=.095` | 30 | 63.27× | 96.76 | 30 題最高分 |
| 變體：1-tier, `k=0.16, dK=.15, dV=.09` | 30 | 60.93× | 95.47 | `exact 12/30` |
| **最終官方提交（本版預設 `k=0.16`）** | — | **70.80×** | **99.98** | **2026/12/12 09:50:01，通過 95.0 門檻，排行榜第 6 名** |

## 關鍵發現

1. **Q 加權 Pre-RoPE Key 是最大壓縮來源**：未去 RoPE 的 Key 受位置旋轉打散，在 `r=48` 仍有 22.3% 相對誤差；逆旋轉回 Pre-RoPE 並依各頻率對的 Query RMS 加權後，`r=48` 未見文本相對誤差驟降至 **4.4%**（`r=64` 僅 **2.6%**），使 Key 從 `K3` 的 `416 b/t` 降到 `131–161 b/t` 且 attention logit RMSE 反而更低。
2. **單 head Value 並非低秩，不能硬截斷維度**：實測單 head V 截斷至 `r=64` 會直接損失 31.1% 能量（比 2-bit Lloyd-Max 更差）；保留全秩 128 維並做 `W_o` 加權 KLT + 層內跨 head 自動分配，才能在把 V 壓到 `~190–210 b/t` 的同時比原版 `V2` 誤差更低。
3. **深層 Attention Sink 必須無損保護**：實測 Qwen3-8B 深層（L25–L35）第 0 顆 token 吸走 **45%–48%** 的 attention 權重，但其 Value 範數比一般 token 小 7–12 倍；若套用一般步長量化，深層殘差誤差會暴增 **+35%–38%**。保留前 4 顆為無損 BF16 僅佔 ~0.04% 總空間，直接根治此問題。
4. **變異數分桶 Bitplane + `zlib` 接近香農熵極限**：將不同變異數的 KLT 通道直接丟進 `zlib` 會損失 ~100 b/t；按靜態 `σ/Δ` 分成 12 桶並拆出一元 bitplane、稀疏 gap 與未壓縮 raw sign bit 後，離 per-channel 理論熵 `H_ch` 僅差約 5%（+17 b/t），且解碼比 `lzma` 快 7 倍。
5. **`keep_ratio=0.16` 完全越過官方掉分懸崖**：`0.125` 官方曾掉到 83–85、`0.145` 官方貼邊拿 `95.98`，本版在 `0.16` 拿到 **`99.98`**（幾乎無損），有整整 `+4.98` 分餘裕；同時確認本地 30 題因 `qa_1_8k_0` 模型答 `'2'` 而標準答案只寫 `'two'`，本地分數比官方嚴格約 3.7–4.5 分。

## 可改進方向

1. **結合 `v2` 證實有效的 36 層 `KL` 敏感度加權（`L35`）但守住低 `dV/dK ≈ 0.60–0.63`**：後續在 `kvzap_klt_v2` 的官方實測（`#712` vs `#721`）證明 `L35` 跨層權重在官方測資上是正向增益，但過度拉高 `v_delta`（`dV/dK > 0.70`）會造成掉分。從本版 `70.80× / 99.98` 出發，維持 `dV/dK ≈ 0.60` 與完整 128 近期窗精度，疊加 `L35` 並微幅放寬步長（如 `0.18/0.11, 0.26/0.165`），最有機會在穩過 95.0 的前提下衝上 **`85×–100×`**。
2. **壓榨最後 ~17 b/t 的無損熵編碼餘裕**：在 `p ∈ [0.17, 0.38]` 的中稀疏區間，`np.packbits + zlib` 仍損失約 3%–5%，可改用靜態 rANS／二進位算術編碼或更細的 16–20 桶切分。
3. **近期窗跨 head 聯合 KLT**：實測同位置 8 個 KV head 的 V 具跨 head 相關性（聯合 KLT 可再省 12%–15% 空間），特別適合 8 head 共享位置的 `recent_tokens` 區段。
4. **釋放 `assets.pt` 空間以引入進階量化／向量碼書**：目前 KVzap-MLP `w1` 佔 72 MiB（int8），若改為 group-128 int4 可騰出約 36 MiB 空間用於學習型殘差向量量化（RVQ）或更精細的校準參數。
