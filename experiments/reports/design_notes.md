# 設計考量、公式與優化技巧

> 本文件說明目前版本中每個方法家族的原理、公式、設計取捨與可優化之處。
> **誠實聲明**：所有方法都是依據論文核心想法寫成的「改寫實作」（Adapted / Partial Reimplementation），
> **沒有**逐一對照官方 repo 與原論文實驗設定驗證（本環境未做該核對）。它們不能稱為「官方復現」。
> 結果均為本地 Qwen3-8B 真實 KV 的結果，**不是**官方排行榜成績。

## 0. 共同定義（框架一律使用）

| 量 | 公式 |
|---|---|
| 原始 KV 位元組 | `B_orig = Σ_layers (|K|·size + |V|·size)`，BF16 時 `size = 2` |
| 壓縮率 CR | `CR = Σ_i B_orig,i / Σ_i B_ser,i`，`B_ser` = `torch.save` 後實際位元組（含 metadata、scale、index） |
| 官方 Performance | `100 · Σ 壓縮後題目分數 / Σ 未壓縮 baseline 題目分數` |
| 資格 | Performance ≥ 95；以 CR（取兩位小數）排序，同分比 Performance |
| 硬限制 | 單題 ≤ 60 s、序列化 ≤ 2× 原始、assets.pt ≤ 100 MiB |
| 重建相對誤差 | `‖X̂ − X‖₂ / ‖X‖₂` |
| Attention 輸出 | `O = softmax(QKᵀ/√d)·V`，GQA 時每個 KV head 服務 `H_q/H_kv = 4` 個 query head |
| Attention 誤差 | `‖Ô − O‖₂/‖O‖₂`；`KL = mean Σ_j p_j (log p_j − log p̂_j)` |

重點：CR 是「總和之比」而非各樣本比值平均；`torch.save` 會寫入 tensor 的**整個 storage**，
所以對大 tensor 取 view 不會變小，必須 `.clone()`（框架測試已驗證）。

## 1. 量化（KIVI 風格）— `kivi_b{8,4,2}`

**公式**（每個 group 做非對稱 min-max）：

```
scale = (max − min) / (2^b − 1),   zero = min
code  = clamp(round((x − zero) / scale), 0, 2^b − 1)
x̂     = code · scale + zero
```
最壞情況誤差 ≤ `scale/2`。

**設計考量**
- **Key 按 channel 量化、Value 按 token 量化**：Key 有少數固定 channel 的大 outlier（跨 token 一致），
  把同一 channel 的 G 個 token 放進同一 group，outlier 只會污染自己的 scale；Value 沒有此結構，
  按 token（沿 channel 方向分組）較貼近 attention 對每個 token 的加權使用方式。
  消融 `tokquant_*`（Key 也按 token）用來檢驗這個設計。
- **Residual window**（`residual=64`）：最近 R 個 token 保持原精度。per-channel 量化需要湊滿 G 個 token 才能算
  scale，尾端不足 G 的 token 本來就不能量化；最近 token 也通常被 attention 最大量使用。
- **group 大小 G**：G 越小 → 精度越高但 scale/zero 開銷越大。每 group 開銷 `2×16 bit`，
  有效位元 `bpe = b + 32/G`：G=32 → `b+1`；G=128 → `b+0.25`。例：b=2, G=32 為 3 bit/值（CR≈5.3 上限）。
- **scale/zero 存 fp16，且用 fp16 後的值來算 code**，讓編碼端與解碼端數值完全一致。
- **bit packing**：2-bit 每 byte 放 4 個值、4-bit 放 2 個。必須真的打包才會反映在 `torch.save` 大小上。

**優化技巧 / 還沒做的**：非均勻量化（KVQuant 的 sensitivity-weighted codebook）、pre-RoPE 量化 Key、
稀疏 outlier 另存（GEAR/KVQuant）、per-layer 位元分配、對 scale 做 entropy coding（`torch.save` 內可再接壓縮，需看是否允許）。

## 2. 低秩殘差 — `gear_b2_r{4,16}`（GEAR 風格，缺 sparse outlier 部分）

先量化，再對殘差 `E = X − X̂_q` 做截斷 SVD 補償：

```
E ∈ R^{n × (H·D)}  ≈  A·B,   A = U_r S_r ∈ R^{n×r},  B = V_rᵀ ∈ R^{r×(H·D)}
X̂ = X̂_q + A·B
```
額外儲存 `(n + H·D)·r·16 bit`；`n` 越大攤提越多，所以長 context 的相對開銷小。
用 `torch.svd_lowrank`（隨機化，固定 seed 以可重現）。

**取捨**：殘差的有效秩通常不低（量化雜訊近似白雜訊），低秩只能抓到「系統性」誤差，
因此效益取決於 KV 結構；本地實測見排名報告。完整 GEAR 還有「2% 稀疏 outlier」一項，本版未實作。

## 3. Token 選擇 — `streaming_*`、`snapkv_*`

**StreamingLLM 風格**：保留前 `s=4` 個 attention sink + 最近 `W` 個 token，`keep = ratio·T`。
零額外 metadata（連續區段）。

**SnapKV 風格**：用最後 `T_q` 個 query（觀察窗）對所有 key 的 attention 估計重要性：

```
score_j = Σ_{i∈window} Σ_{h∈group} softmax_j( q_i·k_jᵀ/√d ) (含 causal mask)
score_j ← AvgPool_{kernel=7}(score_j)          # 保留被重要 token 包圍的鄰近 token
keep top-k per KV head  ∪  window  ∪  sink
```
每個 KV head 各自選 token（head 間長度相同、index 不同），index 以 int16 存（`2 B/token/head`，
相對一個 K/V token 的 512 B 很小）。

**PyramidKV 風格預算**：`ρ_l = ρ·(1 + α(1 − 2l/(L−1)))`，淺層多留、深層少留，平均仍為 ρ。

**重要的介面妥協**：比賽/框架介面要求 `decompress` 回傳完整 `[1,H,T,D]`，
被淘汰的 token 只能以 **0 填補**。K=0 代表 logit=0（不是 −∞），V=0 代表貢獻為 0，
這會讓被淘汰 token 仍分到一小部分 softmax 質量，是這類方法在此介面下被低估的主因。
**可能的優化**：填入使 logit 極小的 key（需知道 query 方向，違反 query-agnostic）、
或讓 index 影響 attention mask（需要改模型 forward，比賽禁止）。

## 4. 混合 — `snapkv_r*_kivi{4,2}`

先選 token，再對保留的 token 做 KIVI 量化：`CR ≈ (1/ρ) × (16/bpe)`。
可疊加的原因：兩者作用在不同維度（token 數 vs 每個值的位元數），誤差大致獨立累積。

## 5. 效率面（60 秒限制）

- 量化/打包全程向量化，無 Python 迴圈（早期 AR(1) 版本因 token 迴圈太慢而改為卷積）。
- SnapKV 的 `T_q × T` attention 在 float32 下 16K 約 134 MB/層，可接受。
- SVD 為最貴的一環（每層一次 `svd_lowrank`），rank 要小。
- 注意：比賽的 60 秒包含整個 `compress → serialize → decompress` 流程。

## 6. 評估設計考量

1. **合成資料 ≠ 真實 KV**：合成只驗證數學正確性與邊界；品質排名一律用真實 Qwen3-8B KV。
2. **重建誤差 ≠ 答案品質**：同樣的 MSE，落在被 attention 看重的 token 上影響大得多，
   因此同時報告 attention 輸出誤差與端到端答案分數。
3. **獨立 process decompress**：防止方法偷偷把狀態存在 `self`（測試已驗證會被抓到）。
4. **介面慣例固定**：KV 涵蓋 `ids[:-1]`，最後一個 prompt token 於生成時輸入。
5. **題目種類有限**：目前只有 passkey / key-value 檢索（共 11 題），能分辨「是否丟了關鍵 token」，
   但不能代表摘要、推理、指令遵循等；結論要保守解讀。
