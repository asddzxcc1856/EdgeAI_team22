# KV cache compression: local comparison

> LOCAL results on real Qwen3-8B KV (n=25 questions per method). **Not official.** Small n -> Performance has coarse granularity (one question = 100/n points); treat close calls as ties.

## 1. Ranking (official rule: Performance >= 95 eligible; rank by CR to 2 decimals)

| # | method | CR | Performance | key rel err | value rel err | attn out rel err | attn KL | top1 agree | compress s | max e2e s | n(fail) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | kvtc_a1.0 | 13.20 | 101.6 | 0.1602 | 0.4293 | 0.1854 | 0.05716 | 0.96 | 1.484 | 5.827 | 25(0) |
| 2 | kvtc_a1.25 | 11.54 | 101.6 | 0.1402 | 0.3862 | 0.1657 | 0.04006 | 0.96 | 1.83 | 6.76 | 25(0) |
| 3 | kvtc_a1.5 | 10.24 | 101.9 | 0.1239 | 0.3497 | 0.1495 | 0.02932 | 0.96 | 2.191 | 7.571 | 25(0) |
| 4 | starkv_e99_q8_z | 9.82 | 95.5 | 0.2045 | 0.2112 | 0.4999 | 0.5195 | 0.92 | 3.791 | 7.437 | 25(0) |
| 5 | xkv_g4_r384_576_q8_z | 9.70 | 98.1 | 0.2043 | 0.2187 | 0.4806 | 0.4285 | 0.84 | 3.442 | 7.118 | 25(0) |
| 6 | kvtc_a1.75 | 9.20 | 101.9 | 0.11 | 0.3177 | 0.1355 | 0.02176 | 0.96 | 2.553 | 7.958 | 25(0) |
| 7 | snapkv_r60_kivi2 | 7.63 | 98.1 | 0.655 | 0.7043 | 0.2941 | 0.2508 | 0.96 | 0.02632 | 2.075 | 25(0) |
| 8 | think_p40_kivi2 | 6.12 | 96.0 | 0.3213 | 0.4151 | 0.4005 | 0.1861 | 0.96 | 0.01924 | 2.034 | 25(0) |
| 9 | adakv_r60_kivi2 | 5.60 | 100.0 | nan | nan | nan | nan | 0.92 | 0.06876 | 6.283 | 25(0) |
| 10 | kivi_b2_z | 5.47 | 101.3 | 0.2071 | 0.4151 | 0.2675 | 0.1045 | 0.96 | 3.358 | 7.419 | 25(0) |
| 11 | turbo_k3v3 | 4.80 | 98.4 | 0.1781 | 0.1823 | 0.2128 | 0.2097 | 0.88 | 0.04805 | 4.019 | 25(0) |
| 12 | think_p50_kivi4 | 4.08 | 96.6 | 0.3119 | 0.08276 | 0.3686 | 0.1446 | 1 | 0.01777 | 2.166 | 25(0) |
| 13 | think_p40_kivi4 | 3.82 | 96.6 | 0.2626 | 0.08276 | 0.2914 | 0.0888 | 1 | 0.01874 | 2.143 | 25(0) |
| 14 | think_p30_kivi4_z | 3.78 | 100.3 | 0.2142 | 0.08276 | 0.2198 | 0.05147 | 0.96 | 5.016 | 10.14 | 25(0) |
| 15 | turbo_k4v4 | 3.71 | 100.6 | 0.09334 | 0.09558 | 0.09642 | 0.03471 | 1 | 0.0583 | 4.519 | 25(0) |
| 16 | kivi_b4 | 3.06 | 105.6 | 0.04104 | 0.08276 | 0.04486 | 0.003725 | 1 | 0.01443 | 2.37 | 25(0) |
| 17 | identity | 1.00 | 100.0 | 0 | 0 | 0 | 0 | 1 | 0.001821 | 2.15 | 25(0) |

### Not eligible

| method | CR | Performance | key rel err | value rel err | attn out rel err | attn KL | top1 agree | compress s | max e2e s | n(fail) |
|---|---|---|---|---|---|---|---|---|---|
| adakv_r40_kivi2 | 7.08 | 93.1 | nan | nan | nan | nan | 1 | 0.06603 | 1.87 | 25(0) |
| official_oscar_k2v2_z | 5.52 | 88.4 | 0.3826 | 0.3888 | 0.4505 | 0.6933 | 0.92 | 3.469 | 11.06 | 25(0) |
| starkv_e97_q8_z | 14.49 | 78.3 | 0.2644 | 0.258 | 0.6723 | 1.104 | 0.72 | 2.865 | 6.258 | 25(0) |
| turbo_k2v2 | 6.81 | 65.2 | 0.3291 | 0.3368 | 0.4378 | 0.7584 | 0.92 | 0.03495 | 3.354 | 25(0) |
| polar_k3_3v3 | 3.94 | 45.4 | 0.2606 | 0.1819 | 0.5746 | 1.829 | 0.8 | 0.02465 | 3.363 | 25(0) |

## 2. Score by task (Performance %, per category)

| method | cwe | fwe | niah_multikey_1 | niah_multikey_2 | niah_multikey_3 | niah_multiquery | niah_multivalue | niah_single_1 | niah_single_2 | niah_single_3 | qa_1 | qa_2 | vt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| identity | 100 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| kivi_b2_z | 167 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| kvtc_a1.0 | 100 | 100 | 100 | 100 | nan | 100 | 114 | 100 | 100 | 100 | nan | 100 | nan |
| kvtc_a1.25 | 100 | 100 | 100 | 100 | nan | 100 | 114 | 100 | 100 | 100 | nan | 100 | nan |
| kvtc_a1.5 | 200 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| kvtc_a1.75 | 200 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| official_oscar_k2v2_z | 67 | 100 | 100 | 100 | nan | 40 | 100 | 100 | 100 | 50 | nan | 100 | nan |
| polar_k3_3v3 | 0 | 60 | 50 | 50 | nan | 0 | 14 | 100 | 100 | 0 | nan | 0 | nan |
| snapkv_r60_kivi2 | 0 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 50 | nan | 100 | nan |
| turbo_k2v2 | 0 | 40 | 100 | 100 | nan | 80 | 43 | 100 | 100 | 0 | nan | 0 | nan |
| turbo_k3v3 | 100 | 100 | 100 | 100 | nan | 80 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| turbo_k4v4 | 133 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| xkv_g4_r384_576_q8_z | 0 | 100 | 100 | 100 | nan | 80 | 114 | 100 | 100 | 100 | nan | 100 | nan |
| adakv_r40_kivi2 | 67 | 100 | 100 | 100 | nan | 80 | 114 | 100 | 100 | 0 | nan | 100 | nan |
| adakv_r60_kivi2 | 100 | 100 | 100 | 100 | nan | 80 | 114 | 100 | 100 | 50 | nan | 100 | nan |
| starkv_e97_q8_z | 0 | 0 | 100 | 50 | nan | 100 | 71 | 100 | 100 | 100 | nan | 100 | nan |
| starkv_e99_q8_z | 0 | 120 | 100 | 100 | nan | 40 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| kivi_b4 | 67 | 100 | 100 | 100 | nan | 100 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| think_p30_kivi4_z | 200 | 100 | 100 | 100 | nan | 80 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| think_p40_kivi2 | 0 | 80 | 100 | 100 | nan | 80 | 114 | 100 | 100 | 100 | nan | 100 | nan |
| think_p40_kivi4 | 0 | 100 | 100 | 100 | nan | 80 | 100 | 100 | 100 | 100 | nan | 100 | nan |
| think_p50_kivi4 | 0 | 100 | 100 | 100 | nan | 80 | 100 | 100 | 100 | 100 | nan | 100 | nan |

## 3. Pareto frontier (no other method has both higher CR and higher-or-equal Performance)

| method | CR | Performance |
|---|---|---|
| starkv_e97_q8_z | 14.49 | 78.3 |
| kvtc_a1.0 | 13.20 | 101.6 |
| kvtc_a1.5 | 10.24 | 101.9 |
| kivi_b4 | 3.06 | 105.6 |

---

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

---

## 7. KVTC（變換編碼）— `kvtc_a{0.75..3.0}`（依論文重寫，非官方碼）
**管線**：de-RoPE → 去相關（PCA）→ 動態規劃配 bit → 分組量化 → zlib。

1. **De-RoPE**：RoPE 讓 K 的低秩結構被位置扭曲。對位置 $p$ 的 K，$K^{raw}_p = R(-p\theta)K_p$，其中 $R$ 為 rotate-half 旋轉
   （$[x_1,x_2]\mapsto[x_1\cos+x_2\sin,\ x_2\cos-x_1\sin]$，$\theta_i = 10^{6\,(-2i/128)}$）。這個旋轉只依賴位置與常數 $\theta$，所以 compress 反轉、decompress 再套回，**不需要模型權重**。
2. **PCA（校正期，一次）**：對每層、K/V 各自，把 8 個 KV head 串成 $p=1024$ 維，取 $n=6\times10^4$ 個樣本位置（排除前 4 個 sink、後 128 個 recent）。
   $\mu=\text{mean}(X)$，$\Sigma=\frac1n (X-\mu)^\top(X-\mu)=V\Lambda V^\top$，只存前 $r=512$ 個特徵向量（fp16）。保留能量 K≈0.97–0.99，V≈0.87+。
   檔案大小：$72\ \text{matrices}\times 1024\times512\times2\,\text{B}=72\ \text{MiB}$（< 100 MiB）。
3. **去相關與還原**：$D=(X-\mu)V$，$\hat X = DV^\top+\mu$。因為 $V$ 正交，重建誤差 $\|X-\hat X\|_F=\|D-\hat D\|_F$（在 $D$ 域最佳化即可）。
4. **動態規劃配 bit**：把 $D$ 的 512 個座標切成 32 組（每組 16 個）。每組選位元數 $b_g\in\{0,1,2,4,8\}$，
   $\min \sum_g E_g(b_g)\ \ \text{s.t.}\ \sum_g b_g \le B$，$E_g(b)$ 為該組在校正資料上以 min-max 量化的總平方誤差（$b=0$ 時即該組能量）。
   以 $(g,\ \text{已用預算})$ 為狀態做背包 DP，$O(G\cdot B\cdot|\{b\}|)$。預算以「相對原座標數 1024 的平均 bit」表示：$a=B\cdot16/1024$；理論壓縮上限 $16/a$。
   結果：前幾個主成分 4–8 bit，後段 0 bit（自然截斷維度）。
5. **量化**：每 (層, 組) 用該 prompt 的 min/max：$\text{scale}=(\max-\min)/(2^b-1)$，shift=min，兩者 fp16；碼打包後再 `zlib`（DEFLATE，level 3）。
6. **保留 bf16 的 token**：前 4（sink）與後 128（recent），因為它們對注意力影響大且最難壓。
7. **為何有效**：K/V 的主成分能量集中，等於在量化前先把「冗餘維度」丟掉（維度軸），並讓剩餘座標的方差分佈可預測，bit 數按方差配置（位元軸）；兩軸正交，疊加後比單純 KIVI 的 2-bit（只有位元軸）高約 2.5×。
**與論文差異（已寫在 `methods/kvtc/kvtc.py` 檔頭）**：PCA 每層獨立而非跨層串接；DP 組大小固定 16；scale/shift 每 prompt 計算；DEFLATE 用 zlib 而非 nvCOMP。
**風險**：`assets.pt` 與校正資料分佈相關（我們用 RULER+LongBench，另一組種子）；隱藏資料差異大時 Performance 可能下降。

## 8. 熵編碼（領域 E）— `*_z`
對任何壓縮物件，把大型 uint8 張量（打包後的量化碼）以 zlib 無損壓縮；解壓位元一致。
實測（真實 Qwen3-8B KV，2-bit 組量化）：零階熵 ≈ 1.75 bit/符號（的 2）→ 理論 −12%；zlib 在打包位元組上 K 約 0.85–0.89、V 約 0.63–0.75（V 有碼間相關，超過零階熵）。
`kivi_b2` CR 4.88 → `kivi_b2_z` 5.44（+11%）。成本：壓縮時間 ≈ 4.5 s（4K）、約 18 s（16K 估計），在 60 s 以內。
**教訓**：`torch.save` 會把 view 的整個 storage 一起序列化 → 殘差/尾端必須 `.clone()`（OScaR adapter 曾因此膨脹 4×）。

## 9. OScaR（旋轉 + 範數分解）— `official_oscar_*`
K：head 維 Hadamard $H_{128}$（自反，$H=H^{-1}$）→ 區塊內 token 維 Hadamard（128 token）→ 逐 token 範數分解 $\tilde k = k/\|k\|_2$（跨 head 與維度，存 fp16 範數）→ 每 channel 以 32 token 為組 min-max 量化。
V：head 維 Hadamard → 每 token 以 32 維為組量化。tail（不足 128 的 token）保 bf16。
動機：Hadamard 把離群 channel 的能量攤平；token 維旋轉讓各 token 的 L2 範數一致；範數分解把 token 間的幅度差異移出量化範圍（解決 per-channel 量化的 token-norm 不均）。
實作：官方變換原樣匯入，打包自己做（官方只有 fake-quant）。本機 4K：k2v2+zlib CR 5.5–5.6，Performance 在 88–102 間（樣本少、雜訊大），**未穩定勝過 KIVI**。

## 10. xKV / STAR-KV 風格（跨層低秩）— `xkv_*`、`starkv_*`
把 $G=4$ 層的 K（或 V）沿 head 串接成 $X\in\mathbb R^{T\times 4\cdot1024}$，截斷 SVD $X\approx (U\sqrt\Sigma)(\sqrt\Sigma V^\top)$，只存兩個薄矩陣（可再量化 8-bit + zlib）。
位元組：$(T+4096)\,r\cdot(\text{lat\_bits}/8)$；$r_K=384,r_V=576$ 時 fp16 約 4.2×，加 8-bit 約 8.4×。STAR-KV 的「自適應 rank」以能量門檻 $\tau$ 取最小 $r$ 使 $\sum_{i\le r}\sigma_i^2/\sum\sigma_i^2\ge\tau$ 近似（論文用可學習 soft threshold）。
本機 4K（25 題）：`xkv_g4_r384_576_q8_z` CR 9.70 / Perf 98.1，**低於 KVTC**（同 CR 下 KVTC Perf 較高）。

## 11. TurboQuant / PolarQuant 風格 — `turbo_*`、`polar_*`
TurboQuant-MSE：$u=x/\|x\|$，$y=\Pi u$（隨機 Hadamard×符號），各座標近似 $\mathcal N(0,1/d)$，以 Lloyd-Max 碼表量化（$b$ bit），存 fp16 範數；解碼 $\hat x=\|x\|\Pi^\top \hat y$。無 QJL 殘差階段。
本機 4K：k4v4 CR 3.7/Perf 100.6、k3v3 CR 4.8/98.4、**k2v2 CR 6.8/Perf 65.2（崩壞）**；PolarQuant 風格（RoPE 配對的極座標）k3/3 CR 3.9/Perf 45（失敗）。與 OScaR 論文在 Qwen3-8B 上第三方 TurboQuant 表現不佳的報告一致。

## 12. Ada-KV（head 自適應預算 + 真正 eviction）— `adakv_*`
SnapKV 視窗分數經 head 內排序後，在所有 head 的前 $H_{kv}\cdot B$ 個分數中全域取 top，決定每個 head 的保留數 $n_h$，再與均勻下限混合：
$\text{cap}_h=\text{round}\big(n_h(1-\alpha)+\alpha B\big)$，$\alpha=0.2$。輸出各 head 不同長度，補齊到最大值並附 `mask [1,8,L]`（比賽介面支援）。
**教訓**：丟 token 類方法在排行榜上崩壞（`snapkv_r40_kivi2`：CR 12.0 / Perf 22.67），而本機 RULER/LongBench 完全看不出 → 本機測資偏寬鬆；之後的方法一律優先走「不丟 token」路線。
