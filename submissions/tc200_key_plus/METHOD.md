# TC200 Key Plus 的方法與依據

[成績、程式與重現步驟](README.md) · [壓縮器](compress.py) · [配對資料](paired.csv)

本版要解決的問題是，壓縮時只有文章與前置指令，還不知道使用者接下來會問什麼。直接從最後幾個 token 猜問題可能丟掉答案需要的線索。我們先從文章結構找出可安全省略的重複內容，再對一般文章估計各層、各 head 的重要位置。保留下來的 KV 先校正注意力，再壓縮預測殘差。

## 1. 程式沿革與本版改動

| 來源 | 對 Key Plus 的貢獻 |
|---|---|
| Jerry 的 [sub14](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/submissions/sub14_tcpc_un16_hbkv/compress.py) 與 [TCPC](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/methods/tcpc/compress.py) | 重建注意力選取、注意力匹配、每個 head 的位元分配、跨 head 閉環預測、純量量化與熵編碼 |
| Jerry 的 [TCPE](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/methods/tcpe/compress.py) | 估算預測器輸入雜訊時使用尚未整數化的模型機率，以免 rANS 的最小頻數改變誤差估計 |
| [TC200](../tc200/README.md) | 依輸入結構選擇位置和精度、稀疏位置共用、詞頻子序列重算、Triton 評分與分塊投影 |
| Precision → Key → Key Plus | 保護表格及欄位、短文提高 K 的相對預算、長文回到較低位元、無損打包輔助欄位 |

原始 sub14 的 Git blob 為 `177359685055e0b15e782f2f3b97dbd893fce885`。本版沿用 [TCPC 固定資產](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/methods/tcpc/assets.pt)，Git blob 為 `c293c43ed1316bd30fdc13af91ad91a7a8836c4b`。這次沒有重訓模型、投影基底或預測器。上游的校正方式可查 [predictive coding](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/docs/predictive_coding.md)、[ECSQ](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/docs/ecsq.md) 和 [TCPA](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/docs/tcpa.md)。

## 2. 資料流與壓縮倍率

模型使用 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)，單題 batch 為 1。36 層，每層 8 個 KV heads 與 32 個 query heads，共用比例為 4，每個向量 128 維。原始 K、V 皆為 bf16。令原始文章長度為 `S`，下面的公式計入每層完整的 K 和 V。

```text
B_raw = 36 × 8 × S × 128 × 2 (K,V) × 2 bytes = 147,456 × S
B_saved = torch.save(payload, buffer) 寫出的位元組數
CR      = sum(B_raw) / sum(B_saved)
```

例如 `S = 8192` 的原始 KV 是 1,207,959,552 bytes。若這一題單獨要達 200×，整個壓縮物件含所有輔助資訊約只有 5.76 MiB。單看量化位元數會漏掉保留位置數、首筆 KV、遮罩、尺度、均值和序列化成本。

```mermaid
flowchart TD
    A[文章與前置指令] --> B[Qwen3 預填 KV]
    B --> C{依輸入結構分流}
    C -->|一般文章、短文件、表格| D[全篇及分塊重建評分]
    D --> E[保留位置與注意力匹配]
    C -->|欄位、重複背景| F[共用稀疏位置]
    C -->|詞頻清單| G[抽樣原始子序列並重算 KV]
    E --> H[移除 K 的 RoPE 並變換基底]
    F --> H
    G --> H
    H --> I[逐 head 預測與殘差量化]
    I --> J[rANS 碼流與輔助欄位打包]
    J --> K[解壓、反變換與位置還原]
    K --> L[從原始 S 送入問題並生成]
```

`compress()` 會讀取 `info["input_ids"]` 的前 `S` 個 token。程式保留介面參數 `queries`，實作自行產生重建查詢。`decompress()` 只讀壓縮物件和由固定資產初始化的解碼表。位置起點 `S` 是依助教回覆採用的本機評估約定。

## 3. 結構分流與精度配置

參見 [常數與分流](compress.py#L17-L134)。K/V 基準預算的單位是**每個保留的 128 維向量所分配的位元數**，並非每個元素使用固定 bit 數。前後長度以 token 計算。

| 分流 | 選取規則 | 固定前 / 後 | K / V |
|---|---|---:|---:|
| `prose`，`S ≤ 8192` | 其餘 head-token 組合保留 11% | 48 / 16 | 332 / 204 |
| `prose`，`S > 8192` | 同上 | 48 / 16 | 172 / 140 |
| `sections` | 密集編號短文件，其餘保留 16% | 64 / 16 | 136 / 136 |
| `table` | 密集鍵值表格，其餘保留 7.3% | 32 / 12 | 200 / 168 |
| `fields`、`outliers` | 全部層與 head 共用選定位置 | 32 / 8 | 256 / 224 |
| `frequency` | 保留指令和依頻率抽樣的子序列 | 0 / 0 | 224 / 192 |

### 壓縮時如何辨認結構

分流先看文字，稀疏路徑再把字元範圍轉回 token。所有判斷都在取得後續問題前完成。

1. **詞頻清單。** 前 220 字元有頻率相關提示時，嘗試解析編號清單，或檢查大量重複的詞彙。要求峰值頻率至少 8、至少 3 種詞。編號與無編號清單分別保留頻率至少達峰值 60% 與 19% 的項目，按 `round(c × (f / f_max)^0.65)` 分散抽樣，`c` 分別為 3 和 12，至少取 1 次。還有限制指令範圍與抽樣筆數。這保留相對頻率線索，會犧牲精確計數。
2. **稀疏欄位與密集表格。** 取前置指令首行中相鄰的英文詞組，在後文找相同片語及鄰近的數字或識別碼。至少 75% 命中附近要有符合格式的內容。總字元長度不超過 `max(512, 0.09 × 文字長度)` 時走 `fields`。若範圍較大且至少有 20 段則走 `table`。
3. **高度重複的背景。** 至少 400 個空白分隔詞，且不同三詞組數少於全部三詞組的 9% 時，保留出現不超過 3 次的三詞組範圍，以捕捉例外事件。
4. **對齊檢查。** 稀疏選取必須能由 fast tokenizer 的 offsets 精確對回相同的 token IDs，且選定位置數須在 1 到 `max(320, 0.08 × S)` 之間。失敗時回到密集評分。`fields` 和 `outliers` 加入固定首尾後去重並排序。`frequency` 取原始 token 子序列，在壓縮階段重算 KV，位置重新排到 `[S − L, S)`。
5. **密集短文件與一般文章。** 對形如「標籤＋數字＋標點」的行首標題分組，最高出現次數為 `n`。滿足 `n ≥ 12` 且 `256n ≥ S` 時走 `sections`，其餘依長度套用 `prose`。這個長度門檻不影響其他分流。

以上規則偏向英文與規律格式。文字格式改變、數字密度過高、罕見片語不含關鍵資訊，都可能讓分流失準。

## 4. 密集路徑如何選位置

[重建評分](compress.py#L584-L680) 採用 Kim 等人的 [KVzip](https://arxiv.org/abs/2505.23416) 所提出的無須預知問題的重建思路，搭配團隊的雙重評分。

- **全篇**把要求重述文章的提示和原文送入重建計算。每個原始 KV 位置取跨重建查詢及對應 GQA 群組的最大注意力機率。能捕捉只有少數查詢用到的線索。
- **分塊**每塊最多 2,000 tokens，後續塊附帶前 8 tokens 提供銜接。局部評分只納入起始位置、對應原文區塊與因果可見的重建部分，累加各查詢對原文區塊的機率。多塊共用投影計算，注意力按區塊分開處理。
- **合併**兩組分數各自在所有層、head 和位置上做百分位排名，再逐項取較大值。將固定首尾設為無限大後，全域 top-k 決定哪些位置保留。若第 k 名同分，實際數量可能略多。

令 `F = min(S, prefix + suffix)`，`r` 為表中的自由位置比例。[選取程式](compress.py#L1034-L1051) 先算出下列全域目標數量。

```text
N = 36 × 8 × F + round(r × 36 × 8 × (S − F))
```

此處總額跨 head 分配，因此不要求每個 head 保留相同長度。實作先嘗試 Triton 核心，初始化時如無法編譯則可退回 PyTorch 注意力計算，時間可能增加。

## 5. 保留後如何修正注意力

[`_am`](compress.py#L682-L778) 對應 Zweiger 等人的 [Attention Matching](https://arxiv.org/abs/2602.16284) 目標。壓縮會改變 softmax 的分母，即使保住高權重的 token，輸出仍可能偏移。程式同時對齊注意力輸出與未正規化注意力的總質量。

設 `z = qKᵀ / √128`、`o = softmax(z)V`，帶撇號者代表只用保留且已修正的 KV。每個 head 都最小化下列損失。

```text
loss = mean(||o' − o||²) / max(mean(||o||²), 1e−12)
     + λ × mean((logsumexp(z') − logsumexp(z))²)
```

採用至多 1,024 個全篇重建探針，對位置做固定亂數種子的擾動，重定位至 `S` 起算的 256 個位置內。約 10% 的探針留作診斷。以 Adam 更新保留的 K/V 殘差 50 步，學習率 0.04、`λ = 1`。跳過單一 head 保留超過 1,024 個位置的情況，保護第一個位置。更新寫入暫存修正值，模型權重與傳入的 KV 不會被最佳化器更新。稀疏分流略過這一整段。

## 6. 從 KV 轉成較便宜的殘差

### 6.1 去除位置旋轉與基底變換

先依原位置對 K 做逆旋轉，V 直接處理。每層、每個 head 分別用固定均值與矩陣做 `y = F(x − μ)`，解碼用 `F⁻¹` 還原。這讓相近內容不必因不同的旋轉角度產生額外差異。位置處理依據 [RoFormer](https://arxiv.org/abs/2104.09864)，變換、量化、熵編碼的整體方向可對照 [KVTC](https://arxiv.org/abs/2511.01815)。實際基底來自團隊資產。

### 6.2 依 head 分配位元

[分配程式](compress.py#L1089-L1098) 使用固定的 `rheads` 檢索重要度。令 `c_h` 為扣除首位置後的保留數量，`r_h` 為重要度。下式的總和跨所有層與 head。

```text
w_h = clip(sqrt(max(r_h / mean(r), 1e−6)), 0.5, 2.5)
m_h = w_h × sum(c) / max(sum(w × c), 1e−9)
budget_K,h = K_base × m_h
budget_V,h = V_base × m_h
```

先限制極端權重，再依實際保留數量正規化。這讓重要 head 能拿到更多位元，又讓整體基準預算近似固定。最終大小仍受量化步長、符號分布與打包成本影響。

### 6.3 跨 head 閉環預測

[`_plan`、`_pc_pred` 與 `_chain`](compress.py#L803-L973) 在同一層、同一 token 的可用 head 之間做預測。

1. K 按 head 0 到 7 編碼。預測 head `h` 時只讀取較早 head 中已還原的同位置 K。
2. V 依相同順序編碼，可使用所有已還原的同位置 K，以及較早 head 的 V。
3. 模型為每層 2,048 維聯合特徵的低秩因子模型，使用 `pc_U`、`pc_ev`、`pc_d`，秩上限 384。按可用來源組合分組，用 Cholesky 與三角求解計算條件預測，將量化雜訊加入來源端的不確定度。
4. 實際編碼的是 `y − prediction`。編碼器每一步都用已量化再還原的值預測下一步，確保解碼器有相同的輸入。沒有可用來源時預測值為零。

### 6.4 純量量化與 rANS

[`_ECSQ`](compress.py#L309-L509) 先扣除每組殘差均值。分量尺度以 `cs = round(16 log₂ σ)` 表示，選擇整數步長碼 `cd`，令 `Δ = 2^(cd/16)`。在靜態高斯模型預估位元成本不超過該 head 預算的條件下，取可用的最細步長。

當 `cs − cd < −48` 時該分量不額外送符號，其餘依 `round(|u|/Δ)` 的概念做帶正負號的純量量化，解碼使用量化格內的模型條件均值。rANS 的整數頻率總和為 65,536，最大支撐範圍和尾端截斷見原始碼。每 12 層將 K 和 V 合成一組碼流，36 層共三組，每條平行 lane 以 4,096 個符號為目標。CUDA Graph 減少反覆啟動核心的成本。

## 7. 壓縮物件與解壓

[`_pack_side` 和 `_unpack_side`](compress.py#L510-L539) 把首筆 KV、殘差均值、尺度碼、步長碼與各 lane 的字數以 16 位元原始表示串接，將高低位元組分開，再用 zlib level 4 壓縮。這一步只重新排列位元組並做無損編碼。量化和位置刪減本身仍有損。

| 欄位 | 內容 |
|---|---|
| `S` | 原始文章長度 |
| `pos` 或 `mask` | 稀疏位置表，或逐層逐 head 的位元遮罩。密集遮罩另以 zlib level 9 編碼 |
| `side` | 上述打包後的輔助欄位 |
| `lanes` | 每組碼流的 lane 數，用來切回字數向量 |
| `w` | rANS 碼流 |

[`decompress`](compress.py#L1101-L1134) 依序解開輔助欄位、還原各位置、解碼 rANS、依相同預測順序加入殘差、反變換、對 K 套回 RoPE，再覆回首筆 bf16 KV。詞頻路徑的首筆取自壓縮時重算的子序列。

- 稀疏路徑各 head 使用相同位置，回傳每層 `(K,V)`。
- 密集路徑每層依該層最長 head 補零，回傳 `(K,V,mask)`。K/V 形狀為 `[1,8,L,128]`，布林 mask 形狀為 `[1,8,L]`。生成時必須遮掉無效位置，並以原本的 `S` 作為後續輸入的起始位置。

## 8. 為什麼短文與長文不同

Precision 對所有一般文章使用 332 / 300。Key Plus 保留相同的 11% 自由位置比例，短文改為 332 / 204，長文改為 172 / 140。名目 K+V 預算分別由 632 降至 536 與 312。保護 K 的動機是降低注意力排序受到的擾動，代價是 V 可用來表示內容的精度變少。這是需要用資料驗證的取捨。

三題容易受量化影響的短文固定總預算 536，獨立生成答案後的字串命中結果如下。

| K / V | 4,784 tokens | 4,925 tokens | 7,342 tokens | 合計 |
|---|---:|---:|---:|---:|
| 236 / 300 | 0 | 1 | 0 | 1 / 3 |
| 284 / 252 | 1 | 1 | 0 | 2 / 3 |
| 332 / 204 | 1 | 1 | 1 | 3 / 3 |

這三題用來選參，沒有獨立估計通過率的能力。後續 18 篇短文的 Key 設定與 Precision 逐題得分一致。另在 75 題配對資料的 21 篇長文中，Key Plus 倍率為 112.48×，Precision 為 56.02×。長文得分有增有減，例如 14,079 tokens 的 C66 從 1 分降到 0 分。8,192 是這批試驗採用的分界，尚無證據支持其他模型或其他資料也使用同一門檻。

## 9. 論文與延伸閱讀

以下列出各項技術的學術脈絡。實際採用的實作以第 1 節的團隊程式和本目錄的 `compress.py` 為準。分流門檻、位元預算與排行榜數據來自本次實驗。

| 文獻 | 與實作的關係 |
|---|---|
| Kim et al. (2025), [KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction](https://arxiv.org/abs/2505.23416) | 用重建文章估計位置重要性，避免依賴未來的問題。 |
| Zweiger et al. (2026), [Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284) | 對齊注意力輸出和總質量。本版採團隊的 Adam 校正。 |
| Staniszewski & Łańcucki (2025), [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815) | 變換編碼、量化與熵編碼的整體思路。本版額外作位置選取和跨 head 預測。 |
| Wu et al. (2024), [Retrieval Head Mechanistically Explains Long-Context Factuality](https://arxiv.org/abs/2404.15574) | 不同注意力 head 對檢索的作用差異。實際重要度由團隊資產提供。 |
| Liu et al. (2024), [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) | K/V 非對稱量化的相關研究。KIVI 主要區分量化軸，本版改變殘差的位元預算。 |
| Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | K 的旋轉位置處理及其逆運算。 |
| Duda (2013), [Asymmetric numeral systems](https://arxiv.org/abs/1311.2540) 與 Giesen (2014), [Interleaved entropy coders](https://arxiv.org/abs/1402.3392) | ANS 熵編碼與多個平行編碼狀態的背景。 |
| Yang et al. (2025), [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) | 使用的模型家族與推論背景。 |
| Hsieh et al. (2024), [RULER](https://arxiv.org/abs/2404.06654) 與 Bai et al. (2023), [LongBench](https://arxiv.org/abs/2308.14508) | 本機長文檢索與問答題型的背景。此處採用本機題組和字串評分，不能直接與原論文榜單比較。 |
