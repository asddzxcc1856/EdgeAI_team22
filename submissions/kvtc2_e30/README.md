# kvtc2_e30：KVTC + query-agnostic eviction

**官方排行榜（2026-12-12 上午）：CR 28.51× / Perf 99.61。** 目前隊上最好的及格成績，CR 是 v2（12.41× / 99.91）的 2.3 倍。

上傳的就是本資料夾的兩個檔案，不要多放其他檔案：

| 檔案 | 大小 | sha256 |
|---|---|---|
| `compress.py` | 25 KB | `6de00890f1d174e6102421c45da2af94c8a94650999ac253549038ad39425a34` |
| `assets.pt` | 72.2 MiB | `220a4a8a1182c73cf43c320b007b12ddcd82ccf90d283b3266d0727eee6bd765` |

`compress.py` 只 import `math`、`os`、`torch`、`triton`。`decompress()` 不用 model，也沒有 hook。

## 一句話

**v2 的 KVTC 完全不動**（de-RoPE + PCA + bit allocation，連 PCA basis 都是 v2 的），只多做一件事：在 `compress()` 裡用 model 算出每個 context token 的重要性（KVzip 的作法，**不看問題**），再依重要性把 token 分成三層：

| 層 | 比例 | 每個 coordinate 的 bits |
|---|---|---|
| 高 | 重要性前 20% | 1.5 |
| 低 | 中間 50% | 0.5 |
| 丟掉 | 最後 30% | 0（`decompress` 不輸出這些 token） |

平均 0.2×1.5 + 0.5×0.5 = 0.55 bit/coord，bf16 是 16 bit，所以 CR ≈ 16 / 0.55 ≈ 29×。CR 幾乎跟長度無關（本機 4k–16k 都在 27.8–28.7×）。

## 先講最重要的發現：為什麼以前的 eviction 在官方都失敗

官方 grader 只 prefill **context**；**問題是在 `decompress()` 之後才餵進去的**。所以 `compress()` 拿到的最後 64 個 queries 只是 context 的結尾，裡面沒有問題。

用這個 query window 挑 token 的方法（SnapKV、PyramidKV、我們的 `kvc_std`、`kvc_tc`）其實等於亂丟，在官方全部崩掉：

| 方法 | 官方 CR / Perf |
|---|---|
| `snapkv_r40_kivi2` | — / 22.67 |
| `kvc_tc_k20` | 41.19 / 30.08 |

但在「問題也有 prefill」的本機測試裡，這些方法都有 95–100。

**結論：要 eviction 只能用不看問題的重要性。** 本機要重現官方的行為，請用 qa-split 的評測方式（`experiments/fwnt_harness/harness/qa_eval.py`）：只 prefill context，問題在 decompress 後才餵。Jerry 的 `--qa-split` 也是同樣的作法。

## 作法

### 1. Token 重要性：KVzip 式的「重述 context」

參考：KVzip（Kim et al., 2025, arXiv 2505.23416）。

1. `compress()` 有 model 可用。在完整的 KV cache 上 teacher-force 一段 feed，放在 position S 之後：
   - `"\n\nRepeat the previous context exactly."`
   - chat template 的 assistant 開頭
   - 整段 context 的 token
2. 也就是讓模型「把 context 再背一次」。
3. 每個 cached token 的分數 = 所有重述 query、該層全部 32 個 head 中，對它最大的 attention probability。結果是 `[36, S]`。
4. 直覺：模型要能重建整段 context，就必須去看某些 token。這些 token 對任何之後的問題都可能有用，所以這個分數不需要知道問題。

**速度。** 重述長度約等於 S，所以要做 2S × 2S 的 attention 外加整個 forward：

- 純 torch 版在 16k 時，5070 Ti 要約 100 s（估計 5090 約 50 s），會超過 60 秒的限制。
- 所以改寫成兩個 Triton kernel：
  - `_attn_fwd`：flash forward（GQA、bottom-right causal），輸出 O 和 LSE。
  - `_maxp`：用 LSE 重算 cached keys 上的 attention probability 並取 max，不需要把 attention 矩陣存下來。
- 16k 時 attention 部分在本機 5070 Ti 要 4.4 s。
- `__init__` 會先 JIT 編譯 kernel，避免第一題被算進時間。Triton 失敗時自動退回 torch 版。
- 本機 compress 最久約 11 s（5070 Ti，模型有部分 offload 到 CPU，比 5090 慢）。官方 30 題全部跑完沒有超時。

### 2. 三層 tier map

- 全部 36 層 × T 個 token **一起排名**（global threshold）。所以每層保留的 token 數不一樣，重要的層自然保留得多。
- 改成每層各自取 30% 會明顯變差（見下面「試過但不好的」）。
- 每個 token 用 2 bit 記錄它在哪一層（2 = 高、1 = 低、0 = 丟掉），打包存。
- 前 4 個 token（attention sink）存 bf16，不參與排名。

### 3. Transform coding（沿用 v2）

- `assets.pt` 就是 v2 `assets.pt` 裡的 `V_k`、`V_v`、`mu_k`、`mu_v`：每層一個 rank-512 的 PCA basis 和平均值，已確認數值完全相同。只拿掉沒用到的 `bits_*` 表。
- **K 的處理：** 先去掉 RoPE，再把每層 8 個 head 接成 1024 維，投影到 PCA basis。
- **高、低兩層分開編碼：**
  1. 每個 PCA component 算該樣本的 mean / std（bf16 存）。
  2. 依 std 用 greedy reverse water-filling 分配整數 bits（0–8）。
  3. 用 Gaussian Lloyd-Max 量化。
- K component 的分配會依 query energy 加權。query energy 來自 `compress()` 拿到的 queries；RoPE pair 的 energy 不受旋轉影響，所以可以這樣用。
- 所有 code 放在同一個 uint8 buffer。`torch.save` 只存 3 個 tensor，overhead 很小。

### 4. decompress（不用 model）

1. 讀 tier map。
2. 依序解碼高、低兩層，PCA 反投影回 1024 維。
3. 被丟掉的 token 不輸出。
4. 保留下來的 token 用**原本的位置**重新加上 RoPE。

每層輸出 `[1, 8, L_l, 128]` bf16，L_l ≤ S，且各層 L_l 不同。官方 decoder 接受這種格式（這次就是用它拿到 99.61）。

## 本機驗證（非官方）

**設定：**
- qa-split：只 prefill context，問題和標準答案在 decompress 後才餵。
- 資料：`qa_held` 前 30 題 + `qa_dev` 前 45 題，RULER 式加 LongBench，4k–16k tokens。
- 模型：Qwen3-8B，在 RTX 5070 Ti 上部分 offload 到 CPU。

**主要指標：** teacher-forced dNLL，也就是未壓縮版答案的 NLL 增加多少。統計三個數：
- dNLL > 0.1 的題數
- dNLL > 0.3 的題數
- argmax disagreements（逐 token 的 argmax 跟未壓縮版不同的次數）

**75 題結果：**

| 版本 | 本機 CR | n(dNLL>0.1) | n(dNLL>0.3) | disagreements | 官方 CR / Perf |
|---|---|---|---|---|---|
| v2 | 12.9 | 8 | 3 | 58 | 12.41 / 99.91 |
| t20（只分層，不丟） | 22.4 | 10 | 4 | 74 | 未交 |
| **e30（本版）** | **28.4** | **12** | **5** | **74** | **28.51 / 99.61** |
| e50（丟 50%） | 34.5 | 13 | 9 | 87 | 未交 |
| e70k（保留 30%，1.0 bit） | 51.4 | 32 | 19 | 128 | 未交 |
| v4 | 40.8 | 31 | 14 | 136 | 38.59 / 83.12 |

**另外有一組生成式 Perf：** 只在 dev 45 題上算，用本機計分方式，所以不是官方分數。

| 版本 | v2 | v4 | e50 | e60 | e70k |
|---|---|---|---|---|---|
| 本機生成 Perf | 96.4 | 94.9 | 102.9 | 95.4 | 91.1 |

**校準心得：**

- **本機生成 Perf 分不出好壞。** v2 和 v4 在本機是 96.4 對 94.9，官方卻是 99.91 對 83.12。dNLL 的統計比較能分出差異。
- **對 eviction 來說，dNLL proxy 偏悲觀。** 用 v2 和 v4 兩個官方點線性內插，e30 預估約 96.5–97，實際是 99.61。
  - 可能的原因：eviction 的誤差集中在少數幾題，而官方是字串比對，小的機率變化不會改變答案。
  - 所以 e50 很有機會也過 95，建議下一輪先試它。

## 試過但不好的

| 嘗試 | 結果 |
|---|---|
| 每層各自取 threshold（`tier_global=0`） | 同樣丟 50%：held 上 n(dNLL>0.3) 從 1 題變 5 題，hotpotqa 有一題 dNLL 2.2 |
| 低層 < 0.5 bit（如 0.35） | 開始出現單題大退化（qasper 1.6） |
| 丟 60% 以上 | dev 生成 Perf 掉到 95.4（e60）、91.1（e70k），風險太高 |
| query-window 重要性（`kvc_std`、`kvc_tc*`） | 官方崩（見上），**不要再交** |

## 重現

在 `experiments/fwnt_harness/` 底下執行：

```bash
# 開發版 compress.py：所有參數可用環境變數 KVT2_* 設定
cp ../../submissions/kvtc2_e30/assets.pt kvtc2/assets.pt

# 產生提交資料夾：參數寫死進 compress.py，關掉本機專用的 cache 和 torch 開關，檢查 import
python -m harness.make_kvtc2_sub submission_kvtc2_e30 bk=0.5 bv=0.5 tier=0.2 bk_hi=1.5 bv_hi=1.5 \
    evict=0.3 sink=4 recent=0 tier_global=1
# → compress.py 的 sha256 應該和上表相同（已確認可以重建出一模一樣的檔案）

# 本機評測（qa-split）
python -m harness.make_data --out data
python harness/make_qa_data.py --out data/qa_held.jsonl --from data/heldout.jsonl
python harness/make_qa_data.py --out data/qa_dev.jsonl --from data/dev.jsonl
KVT2_SCORE_CACHE=1 python -m harness.qa_eval --name e30 --data data/qa_held.jsonl --limit 30 --gpu-mem 9 \
    --codec e30=kvtc2/compress.py#tier=0.2,bk_hi=1.5,bv_hi=1.5,bk=0.5,bv=0.5,evict=0.3
# 加 --gen 會再生成答案並計分（慢很多）
```

## 參數對照（`make_kvtc2_sub` 的 key）

| key | 意義 | e30 |
|---|---|---|
| `tier` | 高層比例 | 0.2 |
| `bk_hi`、`bv_hi` | 高層 K、V 的 bits/coord | 1.5、1.5 |
| `bk`、`bv` | 低層 K、V 的 bits/coord | 0.5、0.5 |
| `evict` | 丟掉的比例 | 0.3 |
| `sink` | 前幾個 token 存 bf16 | 4 |
| `recent` | 最後幾個 token 存 bf16（問題在 decompress 後才餵，所以不需要） | 0 |
| `tier_global` | 1 = 全部層一起排名 | 1 |

## 下一步

- **e50（CR 約 34.6×）：** 已經做好資料夾，也通過兩個 process 的測試，建議下一個時段先試它。
- **進行中的 sweep：** 比較「保留 x%、全部用同樣 bits」和三層兩種方式（CR 39–45×）。Jerry 的筆記提到 precision 比 coverage 重要，本機 held 上 e70k 也比 e70 好，所以值得比較。
- **zlib：** Jerry 量到約可再多 5% CR，代價約 +5 s，還沒加。
