# kvtc3_cu60b35：KVzip 重要性 + KVTC 式 transform coding + ECSQ/rANS

**官方排行榜（2026-12-12 約 17:00）：CR 73.45× / Perf 85.57，沒過 95 門檻，不會列入排名。請不要再交這個設定。**

本文件包含：

- 完整作法（每一步都對照 `compress.py` 的函式）
- 本機分數和官方分數的差距
- 從中學到的教訓
- 參考文獻

隊上目前唯一及格的仍是 `kvtc2_e30`（28.51× / 99.61）。本版和 e30 的 pipeline 相同，差別只有兩個：

- 量化器
- 保留比例和 bit 數

上傳的就是本資料夾的兩個檔案：

| 檔案 | 大小 | sha256 |
|---|---|---|
| `compress.py` | 41 KB | `be1383cd88b3c1aeb7597b12a5212efc803ff76bf97145d7b0a3d5c5f980ebda` |
| `assets.pt` | 72.2 MiB | `220a4a8a1182c73cf43c320b007b12ddcd82ccf90d283b3266d0727eee6bd765`（和 `kvtc2_e30` 的完全相同） |

`compress.py` 只 import `math`、`os`、`torch`、`triton`。`decompress()` 不用 model，也不留 hook。

---

## 0. 一句話與符號

用 model 算出每個 context token 的重要性。這個分數**不看問題**，作法來自 KVzip [1]。接著：

- 丟掉最不重要的 40%。
- 剩下 60% 的 K/V 做三件事：去 RoPE → 每層 joint PCA → ECSQ 量化 + rANS entropy coding，平均每個 coordinate 0.35 bit。
- 架構沿用 KVTC [2] 的 transform coding（PCA + 自適應量化 + entropy coding）。
- 量化器從 Jerry 的 `methods/tce`（`docs/ecsq.md`）移植。

**符號：**

| 符號 | 意義 |
|---|---|
| $S$ | context 長度（token 數） |
| $l$ | layer，0–35 |
| $h$ | KV head，0–7 |
| $D = 1024$ | 每層 8 個 head × 128 維接起來的長度 |
| $r = 512$ | PCA rank |
| $V_l \in \mathbb{R}^{1024\times 512}$, $\mu_l \in \mathbb{R}^{1024}$ | `assets.pt` 裡的 PCA basis 和平均值，K、V 各一套 |
| $b$ | 每個原始 coordinate 平均幾 bit。本版 $b = 0.35$ |

**為什麼 CR ≈ 73×：** 保留 60% 的 token，每個 coordinate 0.35 bit，平均 $0.6 \times 0.35 = 0.21$ bit/coord。bf16 是 16 bit，所以 $16 / 0.21 \approx 76\times$。再扣掉 sink 和 side info，就是 73×。

---

## 1. 整體流程

```
compress(kv, queries, info)                                     decompress(c)   （不用 model）
─────────────────────────────────────────────                   ──────────────────────────────
1. KVzip 重要性：teacher-force「重述 context」  → score [36, S]     1. 讀 header、tier map
2. 全部 (layer, token) 一起排名 → tier map                          2. rANS 解出 K、V 兩條 symbol stream
   前 60% 保留 / 後 40% 丟掉；前 4 個 token 存 bf16                3. 反量化 → PCA 反投影 → 加回 μ
3. 每層：K 去 RoPE → 8 head 接成 1024 維 → 減 μ → 乘 V（512 維）   4. 丟掉的 token 不輸出
4. K 的 component 依 query energy 加權                              5. K 用原本的位置重新加 RoPE
5. ECSQ：每組一個 step Δ（剛好塞進 bit budget）                    6. 每層回傳 [1, 8, 4 + 保留數, 128]
6. rANS：K 一條 stream、V 一條 stream
→ dict（11 個 tensor）→ torch.save
```

---

## 2. 作法細節

### 2.1 Token 重要性：KVzip 的「重述 context」（`_score`、`_tiers`）

**問題：** 官方 grader 只 prefill context，問題在 `decompress()` **之後**才餵進去。所以 `compress()` 拿到的最後 64 個 queries 只是 context 的結尾，裡面沒有問題。用這個 window 挑 token 的方法，例如 SnapKV [7]，在官方全部崩掉：我們的 `kvc_tc_k20` 只有 41.19× / 30.08。所以重要性**必須跟問題無關**。

**KVzip [1] 的想法：** 如果模型要能從 cache「把整段 context 背出來」，它一定會去看某些 token。這些 token 對任何之後的問題都可能有用。

**作法：**

1. 組一段 feed：`"\n\nRepeat the previous context exactly."` + chat template 的 assistant 開頭（含空的 `<think></think>`）+ 整段 context 的 token。context 開頭的 `<|im_start|>user\n` 不算在內。
2. 在**完整、未壓縮**的 KV cache 上，把 feed 放在位置 $S, S+1, \dots$，teacher-force 跑過 36 層。用到的模組是 model 自己的 `q_proj`、`k_proj`、`v_proj`、`q_norm`、`k_norm`、`o_proj`、`mlp`。只在 `compress()` 裡做，不註冊 hook。
3. 第 $l$ 層 cached token $j$ 的分數，是所有 feed query、這一層全部 32 個 query head 中，最大的 attention probability：

$$s_l(j) = \max_{h \in \{1..32\}} \ \max_{t \in \text{feed}} \ \mathrm{softmax}_j\!\left(\frac{q_{h,t}\cdot k_{h,j}}{\sqrt{128}}\right), \qquad j < S$$

   跟 KVzip 原文的差別：原文是每個 KV head 各自取 max，因為它做 per-head eviction。我們是每層一起選 token，所以對整層 32 個 head 取 max。

**速度。** feed 長度約等於 $S$，所以要做 $2S \times 2S$ 的 attention。純 torch 在 16k 時，5070 Ti 要約 100 s（估計 5090 約 50 s），加上其他步驟會超過 60 秒時限。所以寫了兩個 Triton kernel：

- `_attn_fwd`：FlashAttention [10] 式的 forward，用 online softmax [11]，支援 GQA 和 bottom-right causal mask。輸出 O 和 log-sum-exp。
- `_maxp`：拿 LSE 重算 cached key 上的 probability 並取 max，不必存整個 attention 矩陣。
- 16k 時 attention 部分在 5070 Ti 約 4.4 s。`__init__` 會先 JIT 編譯，避免第一題被算進時間。Triton 失敗時自動退回 torch 版。

### 2.2 分層與 eviction（`_tiers`）

- **attention sink：** 前 4 個 token 存原始 bf16，不參與排名 [5]。
- **一起排名：** 其餘 $(S-4)$ 個 token × 36 層的分數**一起排名**（global threshold，stable sort）。前 60% 標成 2（保留），後 40% 標成 0（丟掉）。
  - 結果是每層保留的 token 數不同，重要的層保留得多。這是 layer-wise 預算分配，概念上類似 PyramidKV [9]，但預算由分數自動決定。
  - 改成每層各取 60%，在本機明顯變差：e30 的實驗中，同樣丟 50%，held 上 dNLL > 0.3 的題從 1 題變 5 題。
- **tier map：** 每個 (layer, token) 用 2 bit 記錄，打包成 uint8，約 $36 \times S / 4$ bytes。

> 依重要性給不同精度（mixed precision），這個想法和 MiKV [12]、ZipCache [13] 相同。
> 本版只用了「保留」一層。e30 和 kvtc6 有兩層（高 bit / 低 bit）。

### 2.3 Transform：去 RoPE + 每層 joint PCA（`_rope`、`_compress_ec`）

1. **K 先去掉 RoPE：** 每個 token 依它的位置 $p$ 轉 $-\theta(p)$，base $\theta = 10^6$。
   - 原因：RoPE 會讓同一個語意方向在不同位置轉到不同角度，使 K 的共變異數「被抹平」，PCA 抓不到結構。
   - pre-RoPE 的 K 低秩得多，這也是 KVQuant [6] 對 pre-RoPE key 做量化的理由。
   - decompress 時用**原本的位置**轉回去。
2. **每層把 8 個 KV head 接成 1024 維：** $x \in \mathbb{R}^{1024}$。
3. **投影：** $y = (x - \mu_l)\,V_l \in \mathbb{R}^{512}$。K、V 各一組 basis。
   - $V_l$ 是用校準文字離線算的 PCA（KLT）basis，取前 512 個主成分。
   - 這就是 transform coding [2, 14] 的「去相關」：PCA 之後 component 間近似獨立，能量集中在少數 component。
   - 後面就可以對每個 component 各自做 scalar quantization。
4. `assets.pt` 直接沿用隊上 v2 提交的 `V_k`、`V_v`、`mu_k`、`mu_v`（fp16），每層一組，共 72 MiB。v2 官方 12.41× / 99.91，basis 已驗證可用。

### 2.4 K 的 query-energy 加權（`_kweights`）

K 的誤差 $\Delta k$ 透過 $q \cdot \Delta k$ 影響 attention logit，所以應該最小化**加權**誤差：

$$\mathbb{E}\big[(q\cdot \Delta k)^2\big] \approx \sum_c w_c\, \Delta y_c^2, \qquad w_c = \sum_d V_{dc}^2\, e_d$$

**$e_d$ 怎麼算：**
- 用 `compress()` 拿到的 64 個 post-RoPE queries。
- 每個維度 $d$ 的平均能量 $\mathbb{E}[q_d^2]$。
- 一對 RoPE 維度的能量和跟旋轉角度無關，所以兩維取平均。
- 再把同一個 KV head 對應的 4 個 query head 加總。

**怎麼存：**
- $w$ 正規化到平均 1，存成 `cw = round(8·log2 w)`，int8、每層 512 個。
- 實際的縮放是 $u_c = (y_c - m_c)\cdot 2^{cw_c/16} \approx (y_c - m_c)\sqrt{w_c}$。

在 $u$ 空間用同一個 step 量化，等於在 query energy 大的 component 用更細的 step。V 不加權。

### 2.5 ECSQ：entropy-coded scalar quantization（`_ECSQ`、`_compress_ec`）

**編碼單位：** 每個 (layer, K/V, tier) 是一組。本版每層 K、V 各一組有效：保留層有 token，低層是空的。

每一組做以下 7 步：

1. **平均：** 每個 component 的平均 $m_c$，存 bf16（512 個）。
2. **scale code：** 每個 component 的 RMS $\sigma_c$，量化成 1/16 octave 的 log grid：$cs_c = \mathrm{round}(16 \log_2 \sigma_c)$。
3. **step：** 整組只有**一個** uniform step $\Delta = 2^{cd/16}$。由第 4 步的 rate model 選出**滿足 bit budget 的最細 step**：

$$cd^\* = \min\Big\{ cd \ :\ \sum_c H\big(k_c(cd)\big) \le B \Big\}, \qquad k_c = cs_c - cd + 48, \qquad B = \mathrm{round}(b \cdot 1024) = 358\ \text{bits / vector}$$

   **這就是連續版的 reverse water-filling [16, §10.3.3]：**
   - 所有 component 用同一個 $\Delta$，即每個 component 的失真大約都是 $\Delta^2/12$。這對應到 water level。
   - 變異數小於 water level 的 component，rate 自然趨近 0。
   - 跟整數 bit 分配不同，每個 component 可以拿到**分數 bit**。
4. **rate model $H(k)$：** 量化後的高斯分布。
   - $k$ 的意義是 $\sigma/\Delta = 2^{(k-48)/16}$，共 153 張表。
   - 每張表是 $\mathcal{N}(0, (\sigma/\Delta)^2)$ 被量化到整數 bin 後的 pmf，再算 entropy $H(k)$。
   - 支援範圍是 $|q| \le \lceil 16\,\sigma/\Delta + ½\rceil$，最外面的 bin 吸收尾巴。每個 symbol 的頻率至少為 1，所以 60σ 的 outlier 也能精確還原。
   - $k < 0$（$\sigma/\Delta < 1/8$）的 component 不編碼，解碼時直接用 $m_c$。
5. **量化：** $v = u_c / \Delta$，$q = \mathrm{sign}(v)\cdot\min(\lfloor |v| + ½ \rfloor, Q_k)$。沒有 dead zone：Jerry 測過 θ = 0.15，失真差不到 1%。
6. **重建：** 不是用 bin 中點，而是用高斯分布在該 bin 內的**條件期望（centroid）**$\times \Delta$，再除回權重 $2^{cw/16}$。這是 Lloyd 條件 [17] 對 reconstruction point 的最佳選擇。
7. **side info：** 每組存 $m$（bf16 × 512）、表編號（uint8 × 512，255 表示不編碼）、$cd$（int16）。

**為什麼比 e30 的 Lloyd-Max 整數 bit 好：**
- **理論：** 高 rate 時，uniform quantizer 加理想 entropy coding，離 rate-distortion bound 只差約 0.254 bit/sample，也就是 1.53 dB（Gish & Pierce [3]）。低 rate 時，高斯 source 的 ECSQ 也接近最佳（Farvardin & Modestino [4]）。
- **整數 bit 的問題：** 在 0.3–0.5 bit/coord 這種低 rate，Lloyd-Max 只能給大部分 component 0 或 1 bit，浪費很大。
- **Jerry 的實測：** 在相同 token selection 下，tce 在相同失真時的 CR 是 tc 的約 1.2 倍（`docs/ecsq.md`）。

### 2.6 rANS entropy coder（`_ECSQ.encode`、`_ECSQ.decode`）

用 range variant 的 Asymmetric Numeral Systems（rANS）[8]，在 GPU 上**精確**編碼：

- **機率表：** 16-bit 精度（總和 $M = 2^{16}$）。`__init__` 時在 CPU 上用 float64 建表，結果是 deterministic，compress 和 decompress 兩個 process 建出的表完全相同。
- **state：** 32 bit，每次 renormalization 輸出 16 bit。
- **平行化（interleaved rANS [15]）：**
  - 每條 stream 有 $N$ 個 symbol，分成 $L = \lceil N/4096 \rceil$ 條 lane。symbol $i$ 進 lane $i \bmod L$ 的第 $\lfloor i/L \rfloor$ 步。
  - 編碼和解碼都是 4096 個循序步驟，每步對所有 lane 做向量運算。時間幾乎跟長度無關。
- **格式：** 每條 lane 存 final state 加上它的 words，另存每條 lane 的 word 數（int16）。相對理想 code length 的 overhead 約 0.3%。
- **stream 數：** 先 K 再 V（kind-major），整份 cache 共 2 條 stream。這樣 torch.save 的 tensor 數很少，GPU 記憶體峰值也有上限。

### 2.7 `torch.save` 存的物件

| key | dtype | 內容 |
|---|---|---|
| `h` | int32 [7] | header：S、sink 數、hi、budget、tier 旗標、ECSQ 旗標 |
| `raw` | bf16 | 前 4 個 token 的原始 K/V（36 層） |
| `t` | uint8 | tier map，每個 (layer, token) 2 bit |
| `m`、`q`、`d` | bf16 / uint8 / int16 | 每組的平均、表編號、step code |
| `w` | int8 [36, 512] | K 的 query-energy 權重 code |
| `sk`、`nk`、`sv`、`nv` | int16 | K、V 的 rANS words 和每條 lane 的 word 數 |

**大小分配（本機量測，大約值）：**
- rANS payload：約 96%。
- bf16 sink：固定 590 KB，占 2.6–5%，短 context 比例較高。
- 其他 side info：約 1–2%。

### 2.8 decompress（`_decompress_ec`，不用 model）

1. 讀 header 和 tier map，重建每組有哪些 token、哪些 component 有編碼、用哪張機率表。這些都由存下來的整數決定，encode 和 decode 兩邊完全一致。
2. rANS 解出 K、V 兩條 symbol stream。
3. 每組依序重建：$y = m + \text{centroid}(q)\cdot\Delta / 2^{cw/16}$，$x = y\,V_l^\top + \mu_l$。
4. 丟掉的 token 不輸出。保留的 K 用**原本的位置**重新加 RoPE。
5. 每層回傳 `(key, value)`，shape `[1, 8, 4 + 保留數_l, 128]` bf16。各層長度不同，官方允許這種格式，e30 就是用這個格式拿到 99.61。不需要 mask，因為同一層 8 個 head 保留相同的 token。

**時間：** 在 5070 Ti 上，ECSQ encode 約 1.5 s、decode 約 2 s，跟長度幾乎無關。總時間由 KVzip 打分主導。官方 30 題全部跑完沒有超時。

### 2.9 失敗保護

- **ECSQ 失敗時：** 如果 ECSQ 路徑丟出例外（例如 OOM），`compress()` 會自動改用 e30 的 Lloyd-Max 路徑，tier 相同、bit 數相同。`decompress()` 依 header 第 7 欄判斷格式。
- **Triton 失敗時：** 打分改用純 torch 版。比較慢，但結果等價。

---

## 3. 本機分數 vs 官方分數（重點教訓）

**本機評測方式：**
- qa-split：只 prefill context，問題在 decompress 之後才餵。
- 資料：held 前 30 題，內容是 LongBench [19] 加上我們自己生成的 RULER 式題目，4k–16k tokens。
- 本機生成 Perf 依官方公式計算：100 × Σ 壓縮後分數 / Σ 未壓縮分數。

| 設定 | 內容 | 本機 CR | 本機生成 Perf | 官方 CR / Perf |
|---|---|---|---|---|
| e30（kvtc2） | 20% @1.5 + 50% @0.5 bit，丟 30% | 28.4 | 99.16 | **28.51 / 99.61** ✅ |
| sub9（Jerry） | per-head 保留 25% @1.25 bit | 49.4 | 90.48 | 49.7 / 93.3 ❌ |
| **cu60b35（本版）** | 60% @0.35 bit，丟 40% | 72.3 | 91.04 | **73.45 / 85.57** ❌ |
| t20b10（kvtc6） | 20% @1.0 + 40% @0.25 bit，丟 40% | 51.7 | **99.16** | **51.91 / 87.09** ❌ |

1. **teacher-forced proxy 不可靠。**
   - proxy 是「未壓縮答案的 NLL 增加量」和「argmax 不一致數」。它在 cu60b35 上預估約 97，結果官方是 85.57。
   - 原因：答案是字串比對，某個 token 的機率差一點點就翻轉，整個答案就變了。這種情況在平均值裡看不出來。
2. **本機生成 Perf（held30）也不可靠。**
   - t20b10 在本機和 e30 一樣是 99.16，官方卻低了 12 分。
   - held30 的題型分布和官方不同，不能再拿來選設定。
3. **兩個失敗設定的共同點（假設，尚未驗證）：**
   - 都丟 40%，而且大部分保留的 token 只有 ≤0.35 bit/coord。
   - 對照：e30 最低 0.5 bit、只丟 30%，過了；sub9 只留 25% 但每個 token 1.25 bit，拿到 93.3。
   - 推測官方題目對「大量 token 的低 bit 量化雜訊」比對 eviction 更敏感。
4. **排行榜參考：** 前幾名在 120–186×，Perf 96–99.9，還有很大的空間。從上表看，方向可能是「留少一點、但每個 token 更精確」，再搭配更好的 token selection。

**下一步：** 用 KVPress 的 RULER [18]（`simonjegou/ruler`，13 tasks × 4k/8k/16k，共 39 題）重建本機 proxy。
- 先確認它能重現上表三個官方分數：e30 過，t20b10 和 cu60b35 失敗。
- 能重現，才用它選新設定。
- `harness/make_qa_data.py` 為此加了 `--ruler-root` 和 `--shuffle`。

---

## 4. 重現

在 `experiments/fwnt_harness/` 底下執行：

```bash
cp ../../submissions/kvtc3_cu60b35/assets.pt kvtc3/assets.pt     # 和 kvtc2_e30 的 assets 相同

# 產生提交資料夾：參數寫死進 compress.py（已確認 sha256 和上表完全相同）
python -m harness.make_kvtc2_sub submission_kvtc3_cu60b35 src=kvtc3 tier=0.6 bk_hi=0.35 bv_hi=0.35 \
    evict=0.4 sink=4 recent=0 tier_global=1

# 本機生成評測（qa-split），再用 parse_gen 依官方公式算 Perf
KVT2_SCORE_CACHE=1 python -m harness.qa_eval --name cu --data data/qa_held.jsonl --limit 30 --gen \
    --codec cu60b35=kvtc3/compress.py#tier=0.6,bk_hi=0.35,bv_hi=0.35,evict=0.4 > runs/cu.log
python harness/parse_gen.py runs/cu.log

# 建 RULER proxy（KVPress 的 simonjegou/ruler parquet，放在 <dir>/{4096,8192,16384}/）
python harness/make_qa_data.py --out data/qa_rk.jsonl --seed 7 --ruler 4096:1,8192:1,16384:1 \
    --ruler-root <dir> --shuffle
```

**參數對照**（`make_kvtc2_sub` 的 key）：

| key | 意義 | cu60b35 |
|---|---|---|
| `src` | 從哪個開發版建：`kvtc2` = Lloyd-Max，`kvtc3` = ECSQ | kvtc3 |
| `tier`、`bk_hi`、`bv_hi` | 高層比例，以及高層 K、V 的 bits/coord | 0.6、0.35、0.35 |
| `bk`、`bv` | 低層的 bits/coord（只有一層時不用） | — |
| `evict` | 丟掉的比例 | 0.4 |
| `sink` | 前幾個 token 存 bf16 | 4 |
| `tier_global` | 1 = 全部層一起排名 | 1 |

## 5. 不要交

| 資料夾 | 原因 |
|---|---|
| `kvtc3_cu60b35` | 85.57 |
| `kvtc6_t20b10` | 87.09 |
| `kvc_std`、`kvc_tc*` | 用 query window 挑 token，官方崩掉 |

---

## 參考文獻

**方法直接採用的**

- [1] J.-H. Kim, J. Kim, S. Kwon, J. W. Lee, S. Yun, H. O. Song. *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction.* NeurIPS 2025. arXiv:2505.23416. 程式碼：github.com/snu-mllab/KVzip
  - 本版的 token 重要性（§2.1）。
- [2] K. Staniszewski, A. Łańcucki. *KV Cache Transform Coding for Compact Storage in LLM Inference* (KVTC). ICLR 2026. arXiv:2511.01815.
  - PCA 去相關 + 自適應量化 + entropy coding 的整體架構（§2.3–2.6）。隊上 v2 就是依此實作。
- [3] H. Gish, J. N. Pierce. *Asymptotically Efficient Quantizing.* IEEE Trans. Information Theory 14(5):676–683, 1968.
  - uniform quantizer + entropy coding 的最佳性（§2.5）。
- [4] N. Farvardin, J. W. Modestino. *Optimum Quantizer Performance for a Class of Non-Gaussian Memoryless Sources.* IEEE Trans. Information Theory 30(3):485–497, 1984.
  - entropy-constrained scalar quantization 在低 rate 的表現（§2.5）。
- [5] G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM). ICLR 2024. arXiv:2309.17453.
  - 保留前 4 個 sink token（§2.2）。
- [6] C. Hooper et al. *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization.* NeurIPS 2024. arXiv:2401.18079.
  - 在 pre-RoPE 空間處理 key（§2.3）。
- [8] J. Duda. *Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding.* arXiv:1311.2540, 2013.
  - rANS（§2.6）。
- [15] F. Giesen. *Interleaved Entropy Coders.* arXiv:1402.3392, 2014.
  - 多 lane 交錯的 rANS（§2.6）。
- Jerry, `docs/ecsq.md` 和 `methods/tce`（team branch `Jerry`）。
  - ECSQ/rANS codec 的原始實作和驗證，本版從這裡移植。

**實作用到的**

- [10] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022. arXiv:2205.14135.
  - Triton 打分 kernel 的結構（§2.1）。
- [11] M. Milakov, N. Gimelshein. *Online Normalizer Calculation for Softmax.* arXiv:1805.02867, 2018.
- J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021.
  - RoPE 的定義，用於去 RoPE 和重新加 RoPE。
- Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025.

**理論背景**

- [14] V. K. Goyal. *Theoretical Foundations of Transform Coding.* IEEE Signal Processing Magazine 18(5):9–21, 2001.
  - KLT/PCA + scalar quantization（§2.3）。
- [16] T. M. Cover, J. A. Thomas. *Elements of Information Theory*, 2nd ed., Wiley, 2006, §10.3.3.
  - 平行高斯 source 的 reverse water-filling（§2.5）。
- [17] S. P. Lloyd. *Least Squares Quantization in PCM.* IEEE Trans. Information Theory 28(2):129–137, 1982；J. Max. *Quantizing for Minimum Distortion.* IRE Trans. Information Theory 6(1):7–12, 1960.
  - e30 的 Lloyd-Max 量化器，以及本版的 centroid 重建（§2.5）。

**相關方法（比較或啟發）**

- [7] Y. Li et al. *SnapKV: LLM Knows What You Are Looking for Before Generation.* NeurIPS 2024. arXiv:2404.14469.
  - query-window 打分。在官方協定下失效（§2.1）。
- [9] Z. Cai et al. *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling.* arXiv:2406.02069, 2024.
  - 各層不同預算（§2.2）。
- [12] J. Y. Yang et al. *No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization* (MiKV). arXiv:2402.18096, 2024.
- [13] Y. He et al. *ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification.* NeurIPS 2024. arXiv:2405.14256.
  - [12]、[13] 都是依重要性給不同精度（§2.2）。
- Y. Feng et al. *Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference.* arXiv:2407.11550, 2024.
  - Jerry 的 sub8/sub9 用的 per-head 預算。

**評測資料**

- [18] C.-P. Hsieh et al. *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024. arXiv:2404.06654.
  - 使用 NVIDIA KVPress 的預產生版本 `simonjegou/ruler`。
- [19] Y. Bai et al. *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.* ACL 2024. arXiv:2308.14508.
