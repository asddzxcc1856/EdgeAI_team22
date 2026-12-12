# kvtc3_cu60b35：e30 + ECSQ/rANS，保留 60% token、每個 coordinate 0.35 bit

**官方排行榜（2026-12-12 約 17:00）：CR 73.45× / Perf 85.57，沒過 95 門檻，不會列入排名。請不要再交這個設定。**

這份 README 記錄三件事：
- 作法
- 本機分數和官方分數差多少
- 從中得到的教訓

我們目前仍然只有 `kvtc2_e30`（28.51× / 99.61）及格。

上傳的就是本資料夾的兩個檔案：

| 檔案 | 大小 | sha256 |
|---|---|---|
| `compress.py` | 41 KB | `be1383cd88b3c1aeb7597b12a5212efc803ff76bf97145d7b0a3d5c5f980ebda` |
| `assets.pt` | 72.2 MiB | `220a4a8a1182c73cf43c320b007b12ddcd82ccf90d283b3266d0727eee6bd765`（和 `kvtc2_e30` 的完全相同） |

`compress.py` 只 import `math`、`os`、`torch`、`triton`。`decompress()` 不用 model。

## 一句話

**和 `kvtc2_e30` 相同的部分：**
- token 重要性：KVzip 式的「重述 context」，不看問題。
- 排名方式：全部 36 層一起排。
- transform：de-RoPE 後，每層 8 個 head 接成 1024 維，做 joint PCA，basis 用 v2 的。

**不同的只有兩點：**

1. **量化器：** Lloyd-Max 整數 bit 改成 **ECSQ + rANS**（entropy-coded scalar quantization），從 Jerry 的 `methods/tce`（`docs/ecsq.md`）移植。
2. **配置：** 只分一層，比例如下。

| 層 | 比例 | 每個 coordinate 的 bits |
|---|---|---|
| 保留 | 重要性前 60% | 0.35 |
| 丟掉 | 最後 40% | 0 |

0.6 × 0.35 = 0.21 bit/coord，所以 CR ≈ 16 / 0.21 ≈ 76×。扣掉 sink 和 side info，實際是 73×。

## 量化器：ECSQ + rANS

每一組（layer × K/V × tier）的處理：

1. 每個 PCA component 存一個 bf16 mean。
2. 由這個樣本的 std 算出 scale code，取 1/16 octave 的 log2 grid。
3. **整組只用一個 uniform step Δ。** 選滿足 bit budget 的最細 step，也就是連續版的 reverse water-filling。
4. **entropy coding：** 用量化後高斯分布的靜態機率表，做精確的 rANS 編碼。在 GPU 上跑，4096 lane 平行。
5. **K 的加權：** query energy 的權重改用每個 component 一個 int8 scale code 實現。

**為什麼在低 rate 比 Lloyd-Max 好：** 在 0.3–0.5 bit/coord 時，整數 bit 只能給很多 component 0 或 1 bit。ECSQ 可以給分數 bit，零附近的 symbol 也只要很少的 bit。所以同樣的 bytes，失真低很多。

**時間：** 5070 Ti 上 encode 約 1.5 s、decode 約 2 s，跟長度幾乎無關。官方 30 題跑完沒有超時。

**失敗保護：** ECSQ 路徑如果丟例外，會自動退回 Lloyd-Max 路徑。decompress 依 header 判斷是哪一種格式。

## 本機分數 vs 官方分數（重點）

本機評測方式：
- qa-split：只 prefill context，問題在 decompress 之後才餵。
- 資料：held 前 30 題（LongBench + 我們自己生成的 RULER 式題目），長度 4k–16k。

| 設定 | 內容 | 本機 CR | 本機生成 Perf | 官方 CR / Perf |
|---|---|---|---|---|
| e30（kvtc2） | 20% @1.5 + 50% @0.5，丟 30% | 28.4 | 99.16 | **28.51 / 99.61** ✅ |
| sub9（Jerry） | per-head 保留 25% @1.25 | 49.4 | 90.48 | 49.7 / 93.3 ❌ |
| **cu60b35（本版）** | 60% @0.35，丟 40% | 72.3 | 91.04 | **73.45 / 85.57** ❌ |
| t20b10（kvtc6） | 20% @1.0 + 40% @0.25，丟 40% | 51.7 | **99.16** | **51.91 / 87.09** ❌ |

**教訓：**

1. **teacher-forced proxy 不可靠。** 它在 cu60b35 上預估約 97，結果官方 85.57。原因是單一個 token 差一點點機率就翻轉，整個答案就變了。
2. **本機生成 Perf（held30）也不可靠。**
   - t20b10 在本機和 e30 一樣是 99.16，官方卻差了 12 分。
   - held30 的題型和官方不同，不能再拿來選設定。
3. **兩個失敗設定的共同點（假設，未驗證）：**
   - 共同點是丟 40%，而且大部分保留的 token 只有 ≤0.35 bit。
   - 對照：
     - e30 最低是 0.5 bit、丟 30%，過了。
     - sub9 只留 25%、但每個 token 有 1.25 bit，拿到 93.3。
   - 推測官方題目對「大量 token 的低 bit 量化雜訊」比對 eviction 更敏感。
4. **排行榜參考：** 前幾名都在 120–186×，Perf 96–99.9，代表還有很大的空間。從本表看，大概要「留少一點、但每個 token 更精確」才行。

**下一步：** 用 KVPress 的 RULER 重建本機 proxy，題目是 13 tasks × 4k/8k/16k，共 39 題。
- 先確認它能重現上表三個官方分數：e30 過；t20b10、cu60b35 失敗。
- 重現得了，才用它選新設定。
- `harness/make_qa_data.py` 為此新增了 `--ruler-root` 和 `--shuffle` 兩個參數。

## 重現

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

## 參數對照（`make_kvtc2_sub` 的 key）

| key | 意義 | cu60b35 |
|---|---|---|
| `src` | 從哪個開發版建：`kvtc2` = Lloyd-Max，`kvtc3` = ECSQ | kvtc3 |
| `tier`、`bk_hi`、`bv_hi` | 高層比例，以及高層 K、V 的 bits/coord | 0.6、0.35、0.35 |
| `bk`、`bv` | 低層的 bits/coord（只有一層時不用） | — |
| `evict` | 丟掉的比例 | 0.4 |
| `sink` | 前幾個 token 存 bf16 | 4 |
| `tier_global` | 1 = 全部層一起排名 | 1 |

## 不要交

| 資料夾 | 原因 |
|---|---|
| `kvtc3_cu60b35` | 85.57 |
| `kvtc6_t20b10` | 87.09 |
| `kvc_std`、`kvc_tc*` | 用 query window 挑 token，官方崩掉 |
