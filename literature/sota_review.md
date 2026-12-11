# SOTA 調查（第一輪）：只依 literature/papers/ 內的原始 PDF 核對

範圍：`literature/papers/` 的 9 篇。未放入 PDF 的論文（PRKV、PolarQuant、EntroKV、PuzzleKV、ChunkKV、KVzap 等）**尚未核對**，
貼上來的整理表只當線索。下表數字全部來自 PDF 內文，不同論文的模型、長度、指標不同，不可直接橫比。

## 1. 逐篇證據（模型 / 長度 / 指標 / 結果 / 程式碼）

| 論文 | 領域 | 狀態 | 與 Qwen3-8B 的相關性 | 關鍵數字（原文） | 程式碼 |
|---|---|---|---|---|---|
| LKV (2605.06676) | A+B | arXiv 預印本（內文為 EMNLP 格式） | **有 Qwen3-8B**，LongBench 16 項 + RULER(4K–32K) | LongBench 平均，Qwen3-8B，保留 15%：LKV 45.41；SnapKV 36.72；PyramidKV 34.01；Ada-SnapKV 37.90；DuoAttention 26.85；Full Cache 見 Table 9/11（內文表 1 的 Llama 欄 Full 為 47.48）。保留 10%：LKV 43.17 vs SnapKV 33.31 | **內文未找到程式碼連結**；額外參數 9.56M（Qwen3-8B，約 19 MB bf16，放得進 assets.pt）；訓練 1000 step、batch 64×8、資料 Loom（2K–16K token） |
| OScaR (2605.19660) | C | 投稿中（under review） | **有 Qwen3-8B** | LongBench-E，INT2、group 32：16-bit 49.56；KIVI 47.95；OTT 48.21；TurboQuant+ 2.5-bit 47.56；QuaRot 40.13；**OScaR 48.74** | 有：github.com/ZunhaiSu/OScaR-KV-Quant |
| KVTC (ICLR 2026) | E | 已發表 | 實驗為 Llama 3 / Mistral NeMo / R1-Qwen2.5（**無 Qwen3**） | 論文宣稱最高約 20× 且 <1 分損失；校正 PCA 每個模型一次；校正資料為 1–32K 混合、**移除 RoPE** 後做 PCA | 內文未見；需自行復刻（我先前查 GitHub 也沒有官方碼） |
| xKV (ICML 2026) | D | 已發表 | 有 Qwen（5 處提及 Qwen3），主要實驗 Llama-3.1-8B | 最高約 8×；RULER 64K；官方碼有（已 clone） | abdelfattah-lab/xKV |
| STAR-KV (ICML 2026) | D+C | 已發表 | **無 Qwen** | 論文自述結合量化最高約 20× | 內文未核對 |
| Ada-KV (NeurIPS 2025) | B | 已發表 | 無 Qwen（Llama/Mistral） | LongBench / RULER；官方碼有（已 clone adakv） | FFY0/AdaKV |
| KVzip (NeurIPS 2025) | A | 已發表 | Qwen2.5 / 少量 Qwen3 | 3–4× 縮減；需模型重建上下文 | 已 clone |
| RazorAttention (ICLR 2025) | A/B | 已發表 | 無 Qwen3 | >70% 縮減（論文） | 內文未核對 |
| TurboQuant (ICLR 2026) | C | 已發表 | **無 Qwen** | 3.5 bit 品質中性（Llama） | 無官方碼；OScaR 論文用 TurboQuant+ 第三方實作，在 Qwen3-8B 為 47.56（低於 KIVI 47.95） |

## 2. 對我們有用的結論（只含已核對的）
1. **LKV 是目前證據最強的 A+B 候選**：同在 Qwen3-8B、保留 15%，LongBench 比 SnapKV 高 8.7 分，比 Ada-SnapKV 高 7.5 分；RULER 也有 Qwen3-8B 曲線。
   但**沒有公開程式碼**，要自己訓練（預算比例 0.5→0.15 與溫度 1.0→0.001 的退火、Loom 資料），在共用 4090 上不實際，**暫列「資料/算力不足」**，除非找到 repo。
2. **OScaR 對 Qwen3-8B 的 INT2 有效**，比 KIVI 高 0.8（LongBench-E 平均），與全精度差 0.8。增益小，因為我們已用 KIVI 殘差視窗；官方碼可取 → 值得**用官方碼接進同一協定做 A/B**。
3. **TurboQuant 在 Qwen3-8B 上沒有優勢**（OScaR 論文的第三方實作 47.56 < KIVI 47.95），支持把它降級。
4. **KVTC 沒有 Qwen3 的證據**，但它是唯一包含熵編碼的完整管線，且解壓不需模型權重。障礙已核對：
   - 需移除 RoPE 後再 PCA；比賽給的是已套 RoPE 的 K。RoPE 是已知的逐位置旋轉，可在 compress 內反轉、decompress 再套回（不需模型權重，rope_theta 為常數）。
   - PCA 基底大小：Qwen3-8B 每層 K、V 各 1024 維（8 head×128），36 層共約 75M 參數，fp16 約 150 MB，**超過 100 MiB**；需截斷維度或共用基底（待量測保留維度數）。
   - 無官方程式碼，只能自行復刻。
5. **xKV 在 4K 的本機初測**：rank 384/576 + 8-bit latent 為 CR 8.40、Perf 99.1（22 題），與 SnapKV×KIVI 同量級，未勝出。

## 3. 競賽相容性審查（逐項）
| 方法 | 完整 prefill 統計 | 模型權重 | 放進 assets (≤100MiB) | 60 s | decompress 不用模型 | 判斷 |
|---|---|---|---|---|---|---|
| LKV | 否（只需 K/V 與最後 query） | 否（輔助 MLP 9.6M 參數） | 是（~19 MB） | 是（小 MLP） | 是 | **相容，但要訓練（無碼）** |
| OScaR | 否 | 否 | 是（旋轉/縮放為固定參數；需查官方碼要不要離線校正） | 待測 | 是 | 相容 |
| KVTC | 否 | 否 | **風險：PCA 基底可能 >100 MiB** | 待測 | 是 | 相容但有大小風險 |
| xKV | 否 | 否 | 是（不需 assets，SVD 在 compress 內做） | 4K 已可行；16K 待測 | 是 | 相容 |
| Ada-KV | 否（query 視窗） | 否 | 是 | 是 | 是（用 mask） | 相容；需官方碼接 mask 輸出 |
| KVzip | **需重跑模型做重建** | 是 | - | 可能超時 | 是 | 高風險：compress 階段需模型（`__init__` 有 model，但需驗證可否在 compress 用） |

## 4. 下一輪（依「證據強度 × 相容性 × 可行性」）
1. **E 領域獨立量測**：不依賴 KVTC 全管線，先對我們現有量化輸出測 zlib/zstd/ANS 的位元組節省（不影響準確率）→ 最便宜、最確定。
2. **OScaR 官方碼**接進協定，與 KIVI2 同條件比 CR/Performance（有 Qwen3-8B 證據）。
3. **Ada-KV 官方碼** + 本框架已支援的變長輸出/mask，與 SnapKV 對比（B 領域基準）。
4. **KVTC 復刻**：先量測 Qwen3-8B 的 PCA 有效維度與 assets 大小，再決定是否做。
5. LKV：搜尋是否已有程式碼；沒有就只記錄證據，不投入訓練。
6. 未核對清單（PDF 補上後再審）：PRKV、PolarQuant、EntroKV、PuzzleKV、ChunkKV、KVzap、ThinK、MixKVQ。

## 5. 方法學提醒
- 論文的 LongBench 分數與我們的 RULER Performance（相對於不壓縮基準的比例）**不是同一指標**；
  這份調查只決定「值得實作的順序」，勝負要由我們自己的 Qwen3-8B / RULER / 4K–16K 協定決定。
- 資料來源標註：「已發表」依 PDF 頁首（ICLR/NeurIPS/ICML 格式）判斷；LKV 在 PDF 內為 arXiv 預印本，EMNLP 2026 的接受狀態我無法由 PDF 確認。
