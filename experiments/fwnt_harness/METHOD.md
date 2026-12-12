# KV Cache Compression Hackathon：第一版作法說明

> 對象：本隊成員與課程助教。說明 `compress.py`（第一版提交）怎麼做、為什麼這樣做、實驗結果與風險，並附上每個設計所依據的來源。

> **更新（2026-12-12）：** 官方 grader 是在 `decompress()` 之後才餵問題，所以本文件中用 question window 挑 token 的方法（v4、std、tc）在官方都失效。例如 `kvc_tc_k20` 官方只有 41.19× / 30.08。
>
> 目前最好的是 `submissions/kvtc2_e30`（官方 28.51× / 99.61）：v2 KVTC 加上不看問題的 KVzip 式重要性分層與 eviction。作法見該資料夾的 README。

## 1. 題目重點（我們的理解）

- 模型與資料：Qwen3-8B（bf16，36 層、8 個 KV head、head_dim 128、GQA 32 個 query head、QK-norm、RoPE θ=1e6），長文 QA，prompt 4k–16k tokens，`enable_thinking=False`，greedy decode，以不分大小寫的字串比對計分。
- 排名：效能（相對未壓縮 ×100）須 ≥ 95 才列入排名，之後比壓縮率 = Σ 原始 bf16 KV bytes ÷ Σ `torch.save` bytes。
- 關鍵限制：`compress()` 與 `decompress()` 在不同 process；`decompress()` 不能跑模型、不能用權重；只允許標準庫加 torch、triton、transformers、tokenizers、safetensors、accelerate、huggingface_hub、numpy；只能附一個通用的 `assets.pt`（≤100 MiB）；每筆 60 秒。

**壓縮率是「總和」的比值。** 只要少數幾筆很大，整體就毀了；所以最重要的工作是控制尾端樣本。

## 2. 方法總覽

`compress()` 拿得到完整 KV 與模型，`decompress()` 只拿得到 bytes。因此把所有「智慧」都放在 `compress()`：先用模型算出未壓縮時的答案，再找出能讓模型仍然輸出同一個答案的最小 KV 子集與最低精度，最後實際解壓並驗證後才輸出。

```
full KV ──► 1. Oracle：用完整 KV greedy 出答案（兩種 decode 慣例）
        ──► 2. 打分：答案各步的 query 對 prompt key 的注意力 + 問題視窗 query
        ──► 3. 全域排序（layer × KV head × token），sink token 永遠保留
        ──► 4. 預算搜尋：k = 2,4,8,… tokens/head × 位元配置 {4:2, 3:2, 2:2}
               每個候選：量化 → 打包 → 真的 decompress → 驗證答案
        ──► 5. 逐 token 解碼做最終確認
        ──► 6. LZMA2 熵編碼 → uint8 tensor
decompress：解析 header → 反量化 → 加回平均 → 重新套 RoPE → 每層 (k, v[, mask])
```

## 3. 各元件

### 3.1 Oracle 答案（compress 內先算出「標準答案」）

規則允許 `compress()` 使用模型，所以先用**完整 KV** greedy 解出未壓縮時模型會輸出的答案（最多 64 tokens），當作後續驗證的目標。這個想法與 LookaheadKV 用模型自己的 greedy 回答定義重要性 [L1]、SpecKV／LAQ 用草稿答案當觀察窗 [L2] 一致；不同的是我們能用目標模型本身，所以「草稿」就是真的答案。

評測端怎麼產生第一個答案 token 並未公開，所以同時支援兩種慣例：

| 慣例 | 第一步 | 第一個 token 從哪來 |
|---|---|---|
| C | 把 prefill logits 的 argmax 當第一個 token，放在位置 `seq_len` 餵入 | 完整 prefill，與壓縮無關 |
| A1 | 把 prompt 最後一個 token 再放在位置 `seq_len` 餵一次 | 壓縮後的 cache |

（本地評測另有 A2：最後一個 token 放在位置 `seq_len-1`；它與「新 token 位置接在 `seq_len` 之後」的規定不符，所以不驗證，只觀察。）

### 3.2 Token 重要性打分（answer-aware）

對每一層、每個 KV head、每個 prompt token 打分：

1. **答案步 query**：把 oracle 答案 teacher-forcing 一次，擷取每一層每個答案位置的 post-RoPE query，計算它們對所有 prompt key 的 softmax 注意力，取各答案步的最大值（只取 span 結束前的步，見 3.5）。
2. **問題視窗 query**：評測提供的最後 `query_window=128` 個 prompt token 的 query（SnapKV 的觀察窗 [E1]），取平均後加上。
3. GQA：一個 KV head 對應 4 個 query head，取最大值（Ada-KV／SnapKV 的 GQA 作法 [E4]）。
4. 乘上 value 範數比例（值向量越大，對輸出的影響越大）。
5. 沿 token 方向 max-pool（kernel 5），保留鄰近 token（SnapKV 的 clustering [E1]）。
6. 第 0 個 token（attention sink [E3]）一律保留，以 8-bit 儲存。

### 3.3 全域選擇

把所有 (layer, KV head, token) 的分數放在一起取全域 top-N，不固定每層、每個 head 的預算。重要的 head 自然分到較多 token，不重要的 head 只剩 sink（類似 Ada-KV 的 head-wise 適應預算 [E4]、PyramidKV 的層間差異 [E5]，但由分數直接決定）。各 head 長度不同時，`decompress()` 回傳 `(k, v, mask)`，mask 不計入大小（題目規定）。

### 3.4 量化（本版最關鍵的改進之一）

每個被選中的向量：

1. **Key 先轉回 pre-RoPE 空間**：用位置 t 做反 RoPE。KVQuant 指出 key 在 RoPE 之前的通道結構穩定，RoPE 會把它攪亂 [Q2]。
2. **減去每個 head 的平均向量**（來自 `assets.pt`，用 32 筆與 dev/heldout 不重疊的通用 calibration prompt 離線計算）。實測 Qwen3 的 pre-RoPE key 有 **60–94% 的能量是各 token 共享的平均分量**（QK-norm 的結果；與 massive activation／attention sink 現象相關 [Q6]）。直接量化時，per-vector scale 被這個大分量撐大，真正區分 token 的小分量就被量化雜訊淹沒。
3. **Randomized Hadamard 旋轉**，讓座標接近高斯、能量平均分散（QuaRot [Q3]、TurboQuant [Q4] 的作法）。
4. **Lloyd-Max 高斯碼本**（2/3/4 bit）[Q7]，每個向量一個 fp16 scale，以最小平方法求得（EDEN 的 scale 校正 [Q5]）。
5. Value 不需 RoPE 處理，只減平均、旋轉、量化。

實測（Qwen3-4B，一筆 13k-token 樣本，attention logit 誤差 ÷ 各 token logit 的分散程度，越小越好）：

| Key 位元 | 直接量化 | 減平均（離線 asset） | 減平均（該筆自己的平均） |
|---|---|---|---|
| 2-bit | 0.472 | 0.235 | 0.192 |
| 3-bit | 0.262 | 0.126 | 0.100 |
| 4-bit | 0.137 | 0.065 | 0.052 |

**減平均後的 3-bit key 比原本的 4-bit 還準**，等於省下超過 1 bit。改進前，「保留全部 token、4-bit」會讓模型輸出亂碼（例如 `false left false negative…`），一定要退回 8-bit。改進後 4:2、3:2、2:2 都可用。

位元配置用「K:V」表示，搜尋時在 {4:2, 3:2, 2:2} 中挑最小的可通過組合（V 對量化較不敏感，KIVI 等研究也觀察到 K、V 的敏感度不同 [Q1]）。

### 3.5 驗證：只驗「答案」本身

每個候選都會真的執行 `decompress()`，用壓縮後的 cache 檢查答案還在不在。逐 token 完全一致太嚴格：第一版有大量「假失敗」，例如 `**粗體**` 格式翻轉、答案之後的說明文字不同。所以改成：

1. **Answer span**：從 oracle 輸出中找出真正承載答案的片段。關鍵詞須同時滿足：出現在 context、不在問題視窗、不是虛詞、是罕見詞（含數字，或被 tokenizer 切成多個 token：uuid、隨機字、人名）。span 從第一個到最後一個關鍵詞。沒有關鍵詞時，取第一段非問題詞，到句尾或段落為止。若 span 前面緊鄰一個詞（例如 `Paragraph 16`），一併納入。
2. **Teacher-forced margin 檢查**：只檢查到 span 結束為止的位置。每個位置的 logit margin 須 ≥ min(1.0, 0.5 × 完整 cache 在該位置的 margin)。span 之後的 token 不影響「是否包含答案」。
3. **平手規則**：若失敗位置在答案內，而且完整 cache 自己在那裡的 margin < 0.5（近乎擲硬幣），就接受。baseline 在評測端的數值差異下本來也可能翻轉。
4. **Free-run 檢查**：其他失敗（例如格式 token 翻轉）改用壓縮 cache 實際 greedy 解碼，要求 span 原樣出現，產生 span 的 token 不能是近平手（沿 reference 路徑時用相對門檻）。
5. **最終逐 token 確認**：批次 teacher-forcing 與逐 token 解碼在 bf16 下捨入不同。在 cache 極小時，第一版曾因此在本地評測翻錯一個答案（`Paragraph 16` → `Paragraph 1`）。所以最後再用 q_len=1 逐步解碼確認一次，不過就往上加一階預算（最多 4 階）。

這個「先產生、再用目標模型驗證」的結構，與 speculative decoding 的驗證步驟相同 [V1, V2]（課程 lec9 也有介紹）。

### 3.6 預算搜尋與尾端控制

- 預算階梯：每 head 平均 2, 3, 4, 6, 8, 12, …, 256 tokens。
- **由小往大掃描**（每次約 ×2，通過後再試中間那一階）。驗證結果不單調：低位元 token 越多，雜訊越多，大預算反而可能失敗。所以二分搜尋會被誤導，由小往大掃描才能找到真正小的解。
- 三種位元配置都搜尋，第二、三種只試比目前最佳還小的尺寸。
- **上限 k_max = 256 tokens/head。** 驗證不到的樣本（多為輸出冗長或本身答錯的題目），以 64 tokens/head、4:2 出貨，不驗證。總壓縮率是總和比值，少數幾筆巨大的樣本就能決定整體，必須截斷尾端。
- 時間：搜尋預算 35 秒，加上最終確認與 LZMA，本地最長約 45 秒（Qwen3-4B on RTX 5070 Ti）。

### 3.7 序列化

單一 bytes blob，以 `torch.frombuffer(..., dtype=uint8)` 回傳。注意：直接回傳 Python `bytes`，`torch.save` 會把大於 0x7F 的 byte 重新編碼，體積約變 1.5 倍。blob 內容如下：

- header：magic、flags、L、Hkv、D/8、sink bits、tier 數，以及每個 tier 的 (K bits, V bits)。
- 每個 tier 每個 head 的 token 數（int16）。
- token 位置（每個 head 內差分編碼，int16），pre-RoPE 重建要用。
- sink 的 K/V（8-bit）。
- 每個 tier 的 K、V：fp16 scale 加 bit-packed codes。
- 整個 body 再用 LZMA2 raw 壓一次（標準庫 `lzma`）。Lloyd-Max 的碼不是均勻分布，4-bit 約再省 4.5%。大 blob 改用快速 preset 以控制時間。

`decompress()` 只做 tensor 運算：解析 header、解 LZMA、unpack、反量化、乘回 Hadamard、加回平均、按位置重新套 RoPE、依每個 head 的數量放入 `[1, 8, L_layer, 128]`，數量不同就附 mask。過程中不呼叫模型。

## 4. 實驗

### 4.1 設定

- 模型：開發期用 Qwen3-4B（RTX 5070 Ti 16 GB 放得下，不需 offload）。Qwen3-8B 的結果見 4.4。
- 資料：`data/dev.jsonl`，96 題、4k–16k tokens。內容是 RULER 式合成任務（niah 各變體、vt、cwe）加上 LongBench（hotpotqa、2wikimqa、musique、qasper、multifieldqa_en、triviaqa、passage_count、passage_retrieval_en）。另有 heldout 集，以及產生 `assets.pt` 用的 calib 集（seed 7，與 dev/heldout 不重疊）。
- 評測：`harness/run_eval.py`，以兩個 process 模擬官方流程。Performance 依題目定義＝100 × Σ壓縮後分數 ÷ Σ未壓縮分數；C、A1、A2 三種 decode 慣例分開計算。
- Qwen3-4B 在 dev 上的未壓縮正確率約 0.48，不少 LongBench 題 baseline 就是 0 分，Performance 只由 baseline 答對的題目決定。

### 4.2 版本演進（Qwen3-4B，dev 96 題）

| 版本 | 主要變更 | 壓縮率 | Perf C | Perf A1 | Perf A2 | 最長單筆時間 |
|---|---|---|---|---|---|---|
| identity | 不壓縮 | 1.0 | 100 | 100 | 100 | — |
| v2 | answer-aware 選 token、逐 token 完全一致驗證 | 12.0 | 100 | 95.1 | 102.8 | — |
| v3 | 量化改為 pre-RoPE＋減平均＋Hadamard＋Lloyd-Max（3.4）；只驗答案 span（3.5）；由小往大掃描（3.6）；LZMA | 1026.3 | 99.34 | 98.44 | 90.27 | 46.6 s |
| v4 | span 改用關鍵詞規則並向左延伸；最終逐 token 確認；k_max＝256 | **1956.0** | **99.67** | **99.58** | 88.61 | 42.0 s |

A2 不在驗證範圍內（見 3.1），只供參考。v3 → v4 的壓縮率幾乎翻倍，主要來自 span 規則：舊規則會鎖在答案前的套話（例如 "as follows"），驗證通不過，只好退回大預算。

### 4.3 v4 細項（Qwen3-4B，dev）

各任務（慣例 C）：

| 任務 | 題數 | 壓縮率 | 得分／baseline |
|---|---|---|---|
| niah_single | 8 | 7216 | 8.0 / 8.0 |
| niah_multikey | 8 | 6098 | 8.0 / 8.0 |
| niah_uuid | 6 | 7119 | 6.0 / 6.0 |
| niah_multivalue | 6 | 1778 | 6.0 / 6.0 |
| niah_multiquery | 6 | 764 | 4.25 / 4.0 |
| vt | 6 | 787 | 0 / 0 |
| cwe | 4 | 639 | 0.3 / 0.7 |
| hotpotqa | 8 | 8718 | 2.0 / 2.0 |
| 2wikimqa | 8 | 4038 | 0 / 0 |
| musique | 8 | 2610 | 0 / 1.0 |
| qasper | 6 | 973 | 1.0 / 1.0 |
| multifieldqa_en | 6 | 1409 | 0 / 0 |
| triviaqa | 6 | 3861 | 5.0 / 5.0 |
| passage_count | 4 | 725 | 1.0 / 0 |
| passage_retrieval_en | 6 | 5665 | 4.0 / 4.0 |

- 預算：每 head 平均 token 數的中位數是 8（最大 192）。位元配置：4:2 有 41 題，3:2 有 25 題，2:2 有 30 題。
- Fallback 有 21 題。17 題是時間用完（vt、cwe、passage_count、niah_multiquery：輸出長，或 baseline 本身就答錯），4 題是 k_max 內驗證不過（qasper、triviaqa、musique）。最大的單一 blob（niah_multiquery，5.0 MB）佔總 bytes 的 7.8%。
- **慣例 C、A1 下所有掉分的樣本都是 fallback（未驗證）樣本**：cwe（長清單）、musique 1 題、vt 1 題（A1）、niah_multiquery 1 題（A1）。通過驗證的樣本沒有一題掉分。
- 慣例 A2 下另有預算極小（k=2–4）的樣本輸出亂碼（triviaqa、niah_single、passage_retrieval_en），印證第 5 節第 1 點的風險。

### 4.4 Qwen3-8B：組員共同 benchmark（RULER 4K，13 題）

（執行中，完成後補上）

### 4.5 標準版（`std/compress.py`）：compress 內不跑模型

v4 的壓縮率來自在 compress 內用模型產生並驗證答案（3.1、3.5）。規則字面上允許，但與排行榜上其他隊伍（約 10–35×）的作法差很多，而且依賴我們的 decode 慣例與官方一致（第 5 節第 1、3 點）。標準版改走一般文獻的作法：compress 只看 KV cache 與 question window 的 queries，不跑模型，所以結果不受第一個答案 token 怎麼 decode 影響。

作法：

1. **打分（SnapKV [E1]）**：用 question window 128 個 queries 對全部 prompt keys 算 attention（window 內 causal，fp32 softmax），對 window 取平均，對同一 KV head 的 4 個 query heads 取最大值（GQA），再沿 token 方向延伸：前後各 15 個 token 取完整分數（寬度 31 的 max-pool），之後 48 個 token 內取 0.3 倍（4.6）。
2. **保留哪些 token**：前 4 個 token（attention sink [E3]，8-bit）與最後 128 個 token（問題與 chat template）一定保留；其餘 token 每層保留 25%。原本依 Ada-KV [E4] 分給各 head：每個 head 先拿平均份額的 20%，剩下的給整層分數最高者。官方結果出來後改成每個 head 數量相同，見 4.6。
3. **量化**：沿用 v4 的 codec（3.4）。保留的中段 token 為 K 3-bit／V 2-bit，最後 128 個 token為 4:4。程式也支援依分數把一部分 token 放到較高位元（`KVS_HI`，類似 MiKV／ZipCache 的混合精度 [Q8][Q9]），但實測不如直接提高 K 的位元，預設關閉。
4. **序列化**：header、每個 head 的 token 數、差分編碼的位置、量化碼，最後整段 LZMA。

**第一輪：先調保留比例（中段一律 2:2）。** Qwen3-4B，慣例 A1，實際生成後計分，壓縮率不含 LZMA：

| 中段保留比例（2:2） | 壓縮率 | Perf dev | Perf heldout |
|---|---|---|---|
| 全部保留 | 7.2 | 99.48 | — |
| 50% | 14.0 | 97.71 | — |
| 30% | 22.5 | 98.33 | 98.72 |
| 20% | 32.3 | 94.99 | 97.80 |
| 15% | 41.4 | 92.70 | 95.79 |

- **pool 寬度很重要**：pool 7 時，保留 20% 以 8-bit 存都只有約 66 分（12 題）。掉的主要是 UUID、多值 needle 這類長答案：問題只對到答案的開頭，後半段被丟掉。pool 31 讓一旦有一部分得分高，整段就一起保留，同樣條件下回到約 88 分。
- **生成計分的雜訊很大**：設定之間 1–3 分的差異，幾乎都來自同樣 3–4 題答案在對錯之間翻轉（例如一題 hotpotqa 的日期）。

**30%／2:2 在 Qwen3-8B 上失敗。** 組員 benchmark（13 題）兩個 process 的結果：壓縮率 24.9，Perf 84.9。13 題中掉分的是 niah_single_3 這一題（UUID needle）：

- 正確答案 `9f0fda8d-0537-4ff6-96d7-b3b833094d35`，壓縮後輸出 `9f0d8d8d-0537-4ff6-b6d7-b3b833094d35`。
- 位置都對，只有幾個十六進位字元抄錯，顯示 token 有留住，但 2-bit 量化不夠精確。
- 13 題時一題就值 12.6 分；隱藏測資若有 UUID／數字類 needle，這是主要風險。

**第二輪：改用 teacher-forced 指標調位元。** 為了降低雜訊，把未壓縮時的 A1 答案直接餵進模型（一次 forward），量答案的平均 NLL 增加多少（dNLL）。這個指標連續、雜訊小，也能看到個別字元的抄錯。Qwen3-4B，dev 96 題：

| 設定（保留比例，中段 K:V） | 壓縮率（不含 LZMA） | dNLL |
|---|---|---|
| 全部保留，2:2 | 7.2 | 0.168 |
| 全部保留，4:4 | 3.8 | 0.011 |
| 30%，2:2（第一輪的選擇） | 22.6 | 0.231 |
| 30%，2:4 | 15.9 | 0.191 |
| 30%，4:2 | 15.9 | 0.053 |
| 30%，3:3 | 15.9 | 0.065 |
| 30%，2:2，分數前 25% 改 4:4 | 18.7 | 0.126 |
| **25%，3:2（新預設）** | **22.1** | **0.089** |
| 20%，4:2 | 23.2 | 0.105 |
| 20%，3:2 | 27.0 | 0.122 |
| 15%，4:2 | 30.0 | 0.143 |

- **誤差主要來自 K 的 2-bit 量化，不是丟掉的 token**：全部保留但 2:2，dNLL 就有 0.168。
- **K 的位元比 V 重要得多**：同樣多 bytes，4:2 的 0.053 遠低於 2:4 的 0.191。原因是 K 的誤差會讓 attention 對到鄰近錯的 token，正好是 UUID 抄錯的樣子。
- 因此改成保留 25%、3:2。壓縮率和 30%／2:2 相同，dNLL 少約 60%。
- 最後 128 個 token 的位元也有影響：降到 4:2 時 dNLL 從 0.105 升到 0.130；升到 8:8 時降到 0.096，但壓縮率掉約 8%，所以維持 4:4。

**新預設（25%，3:2）的最終驗證**：兩個 process（壓縮與解壓分開）、含 LZMA、用 `submission_std/` 的提交檔。

| 評測 | 題數 | 壓縮率 | Perf | 備註 |
|---|---|---|---|---|
| Qwen3-8B，組員 benchmark（RULER 4K，cap 64，A1） | 13 | **23.6** | **97.5** | 舊設定（30%，2:2）為 24.9／84.9；UUID 那題這次答對。唯一掉分是 cwe（baseline 0.2 → 0） |
| Qwen3-4B，heldout，慣例 C | 96 | **28.7** | **99.9** | 舊設定為 30.5／99.6 |
| Qwen3-4B，heldout，慣例 A1 | 96 | 28.7 | 99.8 | 舊設定為 98.7 |
| Qwen3-4B，heldout，慣例 A2 | 96 | 28.7 | 102.3 | |

- 本地 8B 是 RTX 5070 Ti 加 CPU offload，單筆 compress 最多 7.1 s；端到端最多 89 s，幾乎都花在 offload 下的逐 token 生成。5090 不需 offload，compress 預期更快。
- LZMA 對 RULER 類題目特別有效：needle 任務的 haystack 是重複句子，pre-RoPE＋減平均之後，重複內容的 K/V 量化碼幾乎相同，LZMA 能找到長的重複片段。niah_single 的壓縮率因此到 43.7，LongBench 類約 23–24。
- 剩下的錯誤：heldout-045 這題 UUID 前半段正確，之後開始重複 `41c0`，看起來是 UUID 後半段被丟掉了。pool 31 只往前後各延伸 15 個 token，答案又出現在問題對到的位置之後。

### 4.6 官方結果與格式修正

**官方排行榜（2026/12/11，上面 25%／3:2 這版）：壓縮率 24.71，Performance 33.06。** 壓縮率和本地 8B 的 23.6 一致，所以 blob 本身沒問題；Performance 卻與本地（97.5／99.8）差非常多。同隊 1mmhg 的版本只做量化、回傳完整長度的 `(k, v)`、沒有 mask，本地 96.8，官方約 90。

我們的輸出和 1mmhg 不同之處：

1. 各 head 保留的 token 數不同（Ada-KV），所以回傳 `(k, v, mask)`，短的 head 補 0、mask 設 False。
2. 每層的 L 不同（每層補齊後的長度不同）。
3. L < seq_len。

規格（2.1 節）說這三種都支援，但我們看不到官方 decoder 的程式。我們在本地模擬幾種可能的 decoder 行為，用 teacher-forced dNLL 比較（Qwen3-4B，dev 前 48 題）：

| 模擬的官方行為 | 已送出（head 數量不同，帶 mask） | 新版（head 數量相同，不帶 mask） |
|---|---|---|
| 正確處理 mask（規格） | 0.074 | 0.087 |
| 忽略 mask | 0.115 | 0.087 |
| mask 擴展到 32 個 query head 時用 `repeat`（對錯 head） | **0.959**（只有 6% 答案一致） | 0.087 |
| 新 token 從快取長度開始編號（不符規格） | 8.17 | 12.7 |

- 「mask 對錯 head」會造成中度崩壞，和官方 33 分最吻合。
- 「從快取長度編號」會讓兩版都完全崩潰，應該接近 0 分而不是 33，因此不太可能。
- 這只是推測，不是確認：我們無法得知官方 decoder 實際的實作。

**修正**：每個 head 保留相同數量（`uniform`），所有層的 L 相同，`decompress()` 只回傳 `(k, v)`，不帶 mask。另外 token 依原位置排序（sink、保留的中段、最後 128 個），新 token 照規格沿用原位置編號。這個格式不依賴官方怎麼處理 mask 與不同長度的層；唯一的依賴是「新 token 沿用原位置編號」，而所有丟 token 的方法都需要這一點。

同時加入向後的加權延伸，修正 UUID 後半段被丟掉的問題：除了前後各 15 個 token 的完整分數外，高分位置之後 48 個 token 內也取得它分數的 0.3 倍。只有很強的匹配（問題直接問到的 key）才會把後面的長答案一起留下；中等分數的位置不會吃掉預算。

| 延伸方式（25%，3:2） | dNLL dev | dNLL heldout | needle 題 A1（heldout／dev） |
|---|---|---|---|
| 前後各 15 | 0.0894 | 0.0926 | 96.85／98.45 |
| 向後 40、向前 8（完整分數） | 0.1141 | 0.0786 | 99.21／97.67 |
| **前後各 15＋向後 48 取 0.3 倍（新預設）** | **0.0934** | **0.0776** | **100.0／98.45** |

新版本地驗證（兩個 process、含 LZMA、`submission_std/`，compress.py md5 `7ead27bc…`）：

| 評測 | 題數 | 壓縮率 | Perf |
|---|---|---|---|
| Qwen3-8B，組員 benchmark（RULER 4K，cap 64，A1） | 13 | 23.5 | 102.5（沒有掉分的題目；cwe 0.2 → 0.4） |
| Qwen3-4B，heldout，C／A1／A2 | 96 | 28.6 | 103.0／103.7／104.2（niah_uuid 6／6；舊版 5／6） |

完整長度、不帶 mask 會怎樣：被丟掉的位置只能補 0，而 key 為 0 的 logit 是 0 不是 −∞，仍會分走 attention。所以如果要回傳完整長度，就一定要靠 mask。不帶 mask 又要正確，只有「長度短、每個 head 數量相同」這一種形式。

同隊的佐證：組員送出的 `snapkv_r40_kivi2` 官方只有 22.67。它的 `decompress()` 把丟掉的位置補 0、回傳完整長度、沒有 mask，正是上面這種情況。組員只做量化、不丟 token 的 KVTC 版（v2）官方是 12.41／99.91。兩個結果都和「格式造成崩壞，丟 token 本身不是原因」一致，但我們的短長度版本仍未經官方驗證。

### 4.7 Key 的 transform coding（`submission_tc/`）

組員的 KVTC 版證明 PCA 加 bit 分配在官方可行。我們把它用在保留下來的 token 上，而且只用在 key。

**作法**（每層、每個 KV head）：

- 對 pre-RoPE、扣掉平均的 key，在「query 加權」的空間做 PCA。權重是 question window queries 各 RoPE 維度對（d, d+64）的能量，與 RoPE 旋轉無關。基底由校正資料離線算好，存在 `assets.pt`。
- 每個樣本實際量測各 PCA 座標的變異數，以 bf16 存進 blob。據此用 greedy 整數 bit 分配（reverse water-filling，Lloyd-Max 誤差），平均 1.5 bits，所以樣本與校正資料不像時也能正確分配。
- 各座標用 Lloyd-Max 量化，每個向量再乘一個最小平方 scale（8-bit log 碼）。
- recent window 的 key 也用同樣方法，平均 3 bits。value 不變，仍是 Hadamard（中段 2 bits、recent 4 bits）。

**teacher-forced 結果**（Qwen3-4B，dev 96 題，未含 LZMA）：

| 設定 | 壓縮率 | dNLL |
|---|---|---|
| 舊版：keep 0.25，Hadamard K3／V2 | 22.1 | 0.095 |
| keep 0.25，K TC 2 | 26.9 | 0.086 |
| keep 0.25，K TC 1.5 | 30.0 | 0.101 |
| **keep 0.25，K TC 1.5，recent K TC 3（新預設）** | **30.4** | **0.094** |
| keep 0.25，K TC 1.25 | 31.8 | 0.122 |
| keep 0.2，K TC 1.5 | 36.4 | 0.136 |
| keep 0.15，K TC 1.5 | 46.3 | 0.229 |

觀察：

- **value 不能用 TC。** needle 題上，V 2 bits 的 TC 是 dNLL 0.036，Hadamard 是 0.009。key 則相反：TC 3 bits 與 Hadamard 3 bits 相同，並可降到 1.5 bits。
- K 用 3 bits 與 8 bits 幾乎沒有差別。中段的主要誤差來自 V 2 bits。
- 在同 bit 數的座標組內再加隨機旋轉（讓分佈接近 Gaussian）沒有幫助，所以關閉。
- 實作上曾踩到的錯：變異數若用 fp16 存，加權後的 key 變異數可達 1e8 會溢位，解碼成 NaN。已改用 bf16。
- `assets.pt` 沒有 TC 資料、或模型不符時，自動退回 Hadamard 3:2，結果仍正確，只是壓縮率較低。

`assets.pt` 用 Qwen3-8B 在校正資料（16 題，與 dev／heldout 不重疊）上產生，36.4 MiB。8B 上 key 的加權誤差：TC 1.5 bits 是 0.0116，舊的 Hadamard 3 bits 是 0.0115。

**本地驗證**（兩個 process、含 LZMA，compress.py md5 `706c6e2d…`，assets.pt md5 `6cba7f3a…`）：

| 評測 | 題數 | 舊版 std（no-mask） | 新版 TC |
|---|---|---|---|
| Qwen3-8B，組員 benchmark（RULER 4K，cap 64，A1） | 13 | 23.5／102.5 | **30.9／97.5**（只有 cwe 0.2 → 0） |
| Qwen3-4B，heldout，C／A1／A2 | 96 | 28.6／103.0／103.7／104.2 | **38.1／98.9／101.4／99.0** |

表內格式為「壓縮率／Perf」。新版 Perf 下降 2–5 點，來自少數幾題翻轉（multifieldqa_en −1、qasper +1、niah_multiquery／multivalue 各 −0.25、cwe −0.1）。compress 最長 12.6 秒（4B，16k，RTX 5070 Ti）。

**降低保留比例**（其餘設定相同，只改預設 `KVS_KEEP`；`assets.pt` 相同）：

| 版本 | keep | 8B 組員 benchmark（13 題） | 4B heldout（96 題），C／A1／A2 | dNLL（4B dev） |
|---|---|---|---|---|
| `submission_tc` | 0.25 | 30.9／97.5 | 38.1／98.9／101.4／99.0 | 0.094 |
| `submission_tc_k20` | 0.2 | 36.4／97.5 | 45.8／101.4／101.2／101.0 | 0.136 |
| `submission_tc_k15` | 0.15 | 44.1／100.0 | 57.6／97.3／97.0／98.3 | 0.229 |

- 生成分數的雜訊約 ±3 點（每題翻轉 1–2 點），dNLL 才看得出 0.25 → 0.2 → 0.15 的品質逐步下降。
- keep 0.15 在 heldout 開始掉 needle：niah_uuid 6 → 5、niah_multivalue 6 → 5.25。Perf 97 離 95 的門檻只剩約一題的餘裕。
- 壓縮率依長度而定：同一版在 4K 的 8B benchmark 比在 4k–16k 的 heldout 低，因為 sink 與 recent window 的固定成本在短 prompt 佔比較大。舊版 std 官方 24.71、本地 8B benchmark 23.6、4B heldout 28.7，官方大約落在兩者之間。

## 5. 風險與待確認事項

1. **第一個答案 token 的 decode 慣例**：我們同時驗證 C 與 A1，A2 不驗證。若官方採用其他方式（例如 A2），極小預算的樣本可能崩壞（本地 A2 在 k=2–4 時偶爾輸出無關文字）。**建議向主辦確認**。若確認是 C，可設 `KVC_VARIANTS=C`，省下 A1 的驗證成本（見 4.3）。
2. **`max_new_tokens` 與比對方式**：oracle 只解到 64 tokens。若官方生成更長，而答案出現在第 64 個 token 之後（多值 niah 的長清單），那部分沒有驗證。若比對是「完全相等」而不是「包含」，span 規則就太寬鬆。
3. **數值差異**：官方 decoder 的 attention kernel 與我們不同，就可能在 margin 很小的位置翻轉。我們用 margin 門檻加最終逐 token 確認來降低風險，但預算極小（k=2–4）的樣本仍然最脆弱。
4. **時間**：本地數字是 Qwen3-4B on RTX 5070 Ti，可視為 Qwen3-8B on RTX 5090 的近似（權重 2 倍、記憶體頻寬約 2 倍）。**送出前須在 5090 上確認每筆 < 60 秒**；超出時調小 `KVC_TIME`。
5. **`assets.pt`** 要用 Qwen3-8B 產生。檔案內有 hidden_size 指紋，型號不符會自動停用平均扣除，結果仍正確，只是壓縮率較差。
6. **隱藏測試集的組成**：我們的 dev/heldout 是 RULER 式合成任務加 LongBench。若隱藏集答案普遍較長，fallback 比例會上升，壓縮率會下降。

## 6. 檔案與重現方式

| 檔案 | 用途 |
|---|---|
| `compress.py` | 提交檔：`KVCompressor`（`compress` / `decompress`） |
| `assets.pt` | 每層每個 KV head 的 pre-RoPE key 平均與 value 平均（fp16，約 147 KB）。**必須用 Qwen3-8B 產生**後才能提交 |
| `harness/common.py` | 本地評測模擬：prefill、擷取 query、獨立實作的 decoder（C/A1/A2）、規則檢查（import 白名單、hook、權重引用、decompress 時禁止呼叫模型） |
| `harness/run_eval.py` | 兩個 process 的評測：process 1 壓縮並 `torch.save`；process 2 重新載入、在模型陷阱下 `decompress`，再解碼與計分 |
| `harness/explore.py` | 快速消融：每筆只 prefill 一次，比較多組設定的驗證後大小 |
| `harness/analyze.py` | 看 bytes 集中在哪些樣本、哪些樣本掉分 |
| `harness/make_data.py` | 產生 dev/heldout/calib 資料（RULER 式合成任務 + LongBench） |
| `harness/make_assets.py` | 產生 `assets.pt` |
| `harness/test_codec.py` | 不需模型的 codec 單元測試（打包、量化誤差、tier、pre-RoPE、round trip） |
| `std/compress.py` | 標準版（4.5）：compress 內不跑模型 |
| `submission_std/` | 標準版提交檔：`compress.py` 加 Qwen3-8B 的 `assets.pt` |
| `harness/test_std.py` | 標準版不需模型的單元測試 |
| `harness/sweep_std.py` | 標準版多組設定比較；`--tf` 用 teacher-forced dNLL（快、雜訊小） |
| `harness/team_bench.py` | 用組員 benchmark 的題目、計分與 baseline，但走官方介面（`KVCompressor(model, tokenizer)`、兩個 process） |

```bash
bash setup_env.sh                                   # uv venv + 比賽指定版本
.venv/bin/python -m harness.make_data --out data            # dev / heldout
.venv/bin/python -m harness.make_data --seed 7 --out data/calib
.venv/bin/python -m harness.make_assets --model Qwen/Qwen3-8B --data data/calib/dev.jsonl --n 32 --out assets.pt
.venv/bin/python -m harness.test_codec
.venv/bin/python -m harness.run_eval --model Qwen/Qwen3-8B --data data/heldout.jsonl \
    --submission compress.py --out runs/final --modes C,A1
.venv/bin/python -m harness.analyze runs/final
```

除錯／實驗用的環境變數（`KVC_*`，例如 `KVC_BITS`、`KVC_KMAX`、`KVC_KFB`、`KVC_VARIANTS`）只在本地有用；提交時不設定，就是文件中的預設值。

## 7. 參考來源

**比賽與課程**

- 〔規格〕KV Cache Compression Hackathon 參賽說明（`hack.pdf`）：介面、計分、規則。
- 〔課程〕Edge AI 課程講義 lec8（KV cache 壓縮）、lec9（speculative decoding）。

**Look-ahead／答案導向的 token 選擇**

- [L1] LookaheadKV，arXiv:2603.10899。
- [L2] LAQ：Lookahead Q-Cache，arXiv:2505.20334；SpecKV，arXiv:2506.08373（用草稿答案當觀察窗）。

**Token eviction 與預算分配**

- [E1] Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation*, 2024. arXiv:2404.14469.
- [E2] Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, 2023. arXiv:2306.14048.
- [E3] Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM), 2023. arXiv:2309.17453.
- [E4] Feng et al., *Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference*, 2024. arXiv:2407.11550.
- [E5] Cai et al., *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling*, 2024. arXiv:2406.02069.

**量化**

- [Q1] Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, 2024. arXiv:2402.02750.
- [Q2] Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*, 2024. arXiv:2401.18079.
- [Q3] Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*, 2024. arXiv:2404.00456.
- [Q4] Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, 2025. arXiv:2504.19874.
- [Q5] Vargaftik et al., *EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning*, 2022. arXiv:2108.08842.
- [Q6] Sun et al., *Massive Activations in Large Language Models*, 2024. arXiv:2402.17762.
- [Q7] S. P. Lloyd, *Least squares quantization in PCM*, IEEE Trans. Information Theory 28(2), 1982；J. Max, *Quantizing for minimum distortion*, IRE Trans. Information Theory 6(1), 1960.
- [Q8] Yang et al., *No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization* (MiKV), 2024. arXiv:2402.18096.
- [Q9] He et al., *ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification*, 2024. arXiv:2405.14256.

**驗證（speculative decoding）**

- [V1] Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, 2023. arXiv:2211.17192.
- [V2] Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023. arXiv:2302.01318.

**資料與模型**

- Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, 2024. arXiv:2404.06654.
- Bai et al., *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*, 2023. arXiv:2308.14508.
- Qwen Team, *Qwen3 Technical Report*, 2025. arXiv:2505.09388.

完整的方法調查（含未採用的 low-rank、merging、cross-layer 等方向）見 `reports/KV cache 壓縮方法調查與策略.md`。
