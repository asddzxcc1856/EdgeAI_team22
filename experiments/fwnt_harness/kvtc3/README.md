# kvtc3：kvtc2_e30 + ECSQ（entropy-coded scalar quantization）

> **官方結果（2026-12-12）：** `cu60b35`（保留 60% @0.35 bit）73.45× / 85.57，沒過 95。
> 下面「本機結果」的 proxy 高估了低 bit 設定，詳見 `submissions/kvtc3_cu60b35/README.md`。

與 `kvtc2_e30`（官方 28.51× / 99.61）相同的地方：
- **token 重要性：** KVzip 式「重述 context」，不看問題，Triton kernel。
- **分層與 eviction：** 全部層一起排名。
- **transform：** de-RoPE 後，每層 8 個 head 接成 1024 維的 joint PCA，basis 和 v2 相同。

唯一的差別是量化器：Lloyd-Max 整數 bit 改成 **ECSQ + rANS**，從 Jerry 的 `methods/tce`（`docs/ecsq.md`）移植。

## 量化器

每組（layer × K/V × tier）的處理：

1. 每個 PCA component 存 bf16 mean。
2. 由 per-sample std 算出 scale code，取 1/16 octave 的 log2 grid。
3. **整組只用一個 uniform step Δ**：選滿足 budget 的最細 step，也就是連續的 reverse water-filling。
4. **entropy coding：** 用量化後高斯分布的靜態表做精確的 rANS 編碼，在 GPU 上跑，4096 lane 平行。
5. **K 的加權：** query energy 權重改用每個 component 一個 int8 scale code 實現（u = (y − m)·w^½）。

**編碼排列：**
- 先 K 再 V（kind-major），每種一條 stream。
- 16k context 時，compress 的額外顯存峰值約 1.8 GiB。

**時間：** 5070 Ti 上 encode 約 1.5 s、decode 約 2 s，每個 K 或 V stream 大致固定、和長度無關。

**失敗保護：** ECSQ 路徑如果丟出例外，會自動退回 Lloyd-Max 路徑。decompress 依 header 分辨格式。

## 為什麼有效

在 0.3–0.5 bit/coord 這種低 rate：
- **Lloyd-Max 的整數 bit：** 很多 component 只能拿到 0 或 1 bit。
- **ECSQ：** 可以給每個 component 分數 bit，零附近的 symbol 用很少的 bit 就能編。

結果是同樣 bytes 下失真低很多。搭配我們的 joint-PCA，「保留多一點 token、每個用少一點 bit」在本機是最好的配置。

## 本機結果（qa-split，非官方）

評測：held 30 題 + dev 45 題，dNLL proxy。

主要指標是「未壓縮時答對的題」上的 argmax disagreements，下表寫作「答對題 dis」。

| 設定 | 說明 | CR（本機） | 答對題 dis（dev 45） | 答對題 dis（75 題） | 官方 |
|---|---|---|---|---|---|
| e30（kvtc2） | 20%@1.5 + 50%@0.5，丟 30% | 28.4 | 17 | 30 | 28.51 / 99.61 |
| sub9（Jerry） | per-head 保留 25% @1.25 | 49.4 | 40 | 71 | 49.7 / 93.3 |
| cu70 | 保留 70% @0.45 | 49.4 | 16 | 29 | — |
| cu60b45 | 保留 60% @0.45 | 57.2 | 16 | held 待補 | — |
| cu70b30 | 保留 70% @0.30 | 72.0 | 20 | held 待補 | — |

## 參數

建置方式：`python -m harness.make_kvtc2_sub <dir> src=kvtc3 tier=<保留比例> bk_hi=<bits> bv_hi=<bits> evict=<1-保留比例> sink=4 recent=0 tier_global=1`

- 只有一層時，`tier` 就是保留比例，`bk_hi`、`bv_hi` 是保留 token 的 bits/coord，`evict` = 1 − tier。
- 要用兩層時，再加 `bk`、`bv` 設定低層的 bits。
