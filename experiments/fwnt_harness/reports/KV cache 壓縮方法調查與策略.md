# 用答案感知驅逐與逐題驗證衝上數百倍壓縮率

對這次 KV Cache Compression Hackathon 的排名指標而言，最有效的路線是把「`compress()` 可以執行完整模型」這項特權用到極致：先用完整 KV 以 greedy 解出模型自己的答案，拿「題目 queries＋答案 queries」對每個 (layer, KV head) 做 token selection，再在 `compress()` 內把候選物件實際序列化、呼叫同一份 `decompress()`、以 teacher-forced 前向檢查答案是否逐 token 重現，替每一題搜尋出最小預算，最後把保留下來的 K/V 量化到 4-bit（後期由驗證決定是否下探到 K4/V2 或 2-bit）並打包成單一 byte blob。已發表的 hybrid 方法在約 95% 保留率下最高只有約 27×（LowRAM-EQ）到 50×（Attention Matching），但它們面對的是 query-agnostic、多問題重用的較難設定；本賽是 query-aware、單一短答案、可逐題自驗，研究團隊估算這條 pipeline 在第二階段可達 100–300×，加上全域預算分配、混合精度與 entropy coding 後可達 300–800×〔推論〕。名次真正取決於兩件事：Σ/Σ 的總和式壓縮率讓 16k 長樣本主宰分子、讓「最難的少數題」主宰分母，而 30 題公開測資在 95 門檻下通常只容許 0–1 題失誤，所以逐題自適應預算與尾端控制比平均壓縮品質更重要。量化方面，Qwen3-8B 的 KV 在 4-bit 幾乎無損，純 scalar 2-bit 卻可能崩潰（HQQ 2-bit 只剩 14.6／90.0）；low-rank、token merging、跨層共享在每個 head 只留 32–256 個 token 的預算下多半只是二階收益，甚至有害。執行上，第一天上午先做出忠實的本地雙程序 harness，08–16 時段交一份幾乎必過的 canary 與一份保守的 SnapKV＋8-bit（約 10–20×），之後每個時段依序疊上驗證迴圈、答案感知計分、全域分配與混合精度。規則上只採用「真實 KV 子集＋量化＋驗證」的 Tier A 作法，以梯度最佳化或儲存答案來「編碼答案」的合成 KV 一律不碰。

> 標記說明：附連結者為已發表文獻；〔規格〕指主辦方 hack.pdf；〔推論〕指研究團隊依位元組算術或元件組合所做的估計，尚未在 Qwen3-8B＋本賽評分下實測；〔本地實測〕指團隊在 torch 2.14 CPU 上的初步量測，尚未在 torch 2.11 評分環境驗證；〔課程〕指課程簡報（Lecture Notes-20261203：lec5 量化、lec8 KV cache、lec9 speculative decoding）。

## 計分規則讓 16k 長樣本與最難的幾題決定名次

主辦方把壓縮率定義為「所有測資原始 bf16 KV bytes 的總和 ÷ 所有 `compress()` 回傳物件經 `torch.save` 後 bytes 的總和」，tensor 以 numel × element_size 計，bool 每個元素算 1 byte，每個 tensor 另有數百 bytes 格式資訊，序列化後超過原始大小 2 倍直接判失敗〔規格〕。Qwen3-8B 每個 token 的完整 KV 是 36 層 × 2（K、V）× 8 個 KV head × 128 維 × 2 bytes＝**147,456 B（144 KiB）**，4k prompt 約 576 MiB、16k 約 2.25 GiB。最直觀的預算單位是「每個 (layer, KV head) 平均保留 k 個 token」：壓縮後大小約為 288 × k × 每個 token-head 的 K+V 位元組，bf16 是 512 B，8-bit（每個 128 維向量附一組 fp16 scale＋zero）是 264 B，4-bit 是 136 B，2-bit 是 72 B。下表是純位元組算術〔推論〕；header、計數與 container 開銷約 2 KB，在這些尺寸下可以忽略。

| 每個 head 保留 k | 精度 | 每題大小 | 4k 樣本 | 8k 樣本 | 16k 樣本 |
|---|---|---|---|---|---|
| 1024 | bf16 | 144 MiB | 4.0× | 8.0× | 16.0× |
| 1024 | 8-bit | 74.3 MiB | 7.8× | 15.5× | 31.0× |
| 512 | 4-bit | 19.1 MiB | 30.1× | 60.2× | 120.5× |
| 256 | 4-bit | 9.6 MiB | 60.2× | 120.5× | 240.9× |
| 128 | 4-bit | 4.8 MiB | 120.5× | 240.9× | 481.9× |
| 128 | 2-bit | 2.5 MiB | 227.6× | 455.1× | 910.2× |
| 64 | 4-bit | 2.4 MiB | 240.9× | 481.9× | 963.8× |
| 32 | 4-bit | 1.2 MiB | 481.9× | 963.8× | 1,927.5× |

這張表透露的第一個策略事實是：**同一個絕對預算在 16k 樣本上的壓縮率是 4k 樣本的 4 倍**，而 Σ/Σ 的總和式定義讓長樣本主宰分子、每一題的壓縮後位元組則平等地累加到分母。因此預算應以「每題絕對位元組」思考，隨題目難度而非長度伸縮，用「保留固定比例」反而會把長樣本的優勢平白送掉。第二個事實更關鍵：**分母會被最難的少數題吞掉**。假設 30 題平均長度 10k，全部以 k=64、4-bit 通過時總壓縮率約 602×；只要其中 3 題需要 k=512，總壓縮率就掉到約 354×；若有 1 題退回 k=1024 的 bf16，總壓縮率只剩約 202×，同一個退路改用 4-bit 則約 402×〔推論〕。尾端控制（上限、量化退路）對名次的影響不亞於平均壓縮品質。

門檻面同樣嚴苛。Performance＝100 × Σ 壓縮後各題分數 ÷ Σ 未壓縮各題分數，低於 95 不列入排名；及格者中壓縮率高者優先，比到小數第 2 位〔規格〕。若未壓縮模型在 30 題中答對 C 題，可容許的失誤數是 ⌊0.05C⌋：C 小於 20 時一題都不能錯，20 到 39 題之間只能錯一題〔推論〕。這個「0–1 題」的餘裕還得吸收數值誤差造成的翻轉，因此正確心態是把每一題都當成必須重現未壓縮答案。隱藏測資也計入最終成績，隱藏 performance 低於 60 還有額外扣分〔規格〕，在公開 30 題上調出來的固定預算，遇到分布偏移時最脆弱。

第三組事實來自介面。`compress()` 拿到每層完整的 post-RoPE K/V [1,8,seq,128]、prompt 最後 W 個 token 的 post-RoPE queries [1,32,W,128]（`query_window` 可調，≤0 表示全部）、`info` 內的 `input_ids` 與 `context_length`，可透過 `observe_prefill` 取得每層 hidden states 與全部 Q/K/V，也可以執行模型；`decompress()` 在另一個程序執行，期間模型權重被暫時清空，呼叫模型或任何子模組即判失敗〔規格〕。由於 K 是 post-RoPE、新 token 的位置從原始 seq_len 往下編，保留下來的 key 自帶位置資訊，**純驅逐不需要存 token index**，只需存每個 (layer, head) 的保留數；per-head mask 不計大小，每層 L 可以不同〔規格〕。幾個隱性成本必須避開：SnapKV 慣例中把整段 observation window 原樣保留，若是 64 個 bf16 token 就是 9 MiB，會把平均 10k 樣本的壓縮率上限鎖在約 160×；一個 bf16 的 attention sink token 橫跨 288 個 head 也要 144 KiB，約等於 k=64、4-bit 整題大小的 6%〔推論〕。時間上，每題 60 秒包含 prefill、observe_prefill、compress、序列化、decompress 與 decode，評分總時間為題數 × 60 秒且含兩次載入模型與 `__init__`；任何一題超時、殘留 hook 或形狀錯誤都會讓整份繳交失敗並計次，而失敗時只顯示錯誤類型、階段與行號〔規格〕。

## 文獻全景：只有 token selection 能單獨跨過百倍

七個方法家族裡，只有 token selection 能單獨把壓縮率推過百倍；量化是穩定的第二乘數；其餘家族在本賽的極小預算下多半只提供 1.2–2× 的邊際收益，或已在 Qwen3-8B 上被證明有害。下表先給全景，後續各小節說明證據與取捨。

| 方法家族 | 代表方法 | 與本賽最相關的已發表數據 | 在本賽的角色 |
|---|---|---|---|
| Token eviction／預算分配 | SnapKV、PyramidKV、Ada-KV、HeadKV、CAKE、LAVa、CriticalKV、LaProx | Qwen3-8B query-aware LongBench：128L 時 SnapKV 83–86%、LaProx 90%；256L 時 SnapKV 92.7%（[DeferKV](https://arxiv.org/html/2610.06286)、[LaProx](https://arxiv.org/html/2605.07234)） | 壓縮率主乘數 |
| Answer-aware／lookahead | LAQ、SpecKV、LookaheadKV、DeferKV、DGE、LORE-KV | DeferKV 在 Qwen3-8B 256L 達 95.4%；DGE 在 Qwen2.5-7B 每 head 32–128 token 約 99%（preprint）（[DeferKV](https://arxiv.org/html/2610.06286)、[DGE](https://arxiv.org/html/2609.33334)） | 計分核心 |
| Scalar 量化 | KIVI、KVQuant、OScaR、TurboQuant、HQQ | Qwen3-8B 2-bit：KIVI 96.8%、OScaR 98.3%、QuaRot 81.0%（[OScaR](https://arxiv.org/html/2605.19660v1)）；HQQ 4-bit 89.3／90.0、2-bit 14.6／90.0（[KVDiagnosis](https://arxiv.org/html/2608.09412)） | 第二乘數（×3.8–7） |
| VQ／codebook | CQ、CommVQ、GSRQ、TaSQ、NOVA-KV | Qwen3-8B：GSRQ-2 90.4%、GSRQ-1 46.4%（[GSRQ](https://arxiv.org/html/2607.01065)）；NOVA-KV 2.22 bits 97.6%（[NOVA-KV](https://arxiv.org/html/2608.04074v1)） | 時間允許才做 |
| Low-rank／channel pruning | Palu、ShadowKV、xKV、AttSVD、PuzzleKV、VarRate、ThinK、LeanK | Qwen3-8B：AttSVD 50% cache 無損；PuzzleKV 1.7× 保留 99.3%、INT4 係數 5.3× 保留 98.7%（[AttSVD](https://arxiv.org/html/2610.06927)、[PuzzleKV](https://arxiv.org/html/2608.23843)） | 小幅加成，限離線 basis |
| Token merging | CaM、D2O、KVMerger、KeepKV、GRKV | Llama-3.1-8B 10% 預算：CaM、D2O 低於純 SnapKV，GRKV refit +0.6（[GRKV](https://arxiv.org/html/2605.31105)） | 只取 refit 概念 |
| 跨層共享／預測編碼 | MiniCache、KVSharer、xKV、VFold、AQUA-KV、LowRAM、XQuant | MiniCache 在 Qwen3-8B RULER-16K 僅 6.19（全量 93.14）（[VFold](https://arxiv.org/html/2610.12338)） | 不採用 |
| Hybrid | MiniKV、ZipCache、RDKV、LowRAM、Attention Matching | 約 95% 保留下最高約 27×（LowRAM-EQ）；AM 在部分 QA 達 50×（[LowRAM](https://arxiv.org/html/2611.07025v1)、[Attention Matching](https://arxiv.org/html/2602.16284)） | 架構參考 |
| Test-time 最佳化 | Cartridges、Latent Compaction、KVSculpt、Cramming | Latent Compaction RULER 32× 保留 96.7%；Cartridges 每個 context 約需 8×H100 上 30 分鐘（[Latent Compaction](https://arxiv.org/html/2610.20582)、[Cartridges](https://arxiv.org/html/2506.06266v3)） | 規則灰區，不採用 |
| Query-agnostic scorer／trained gate | KVzip、KV²、Expected Attention、DuoAttention、KVzap、Fast KVzip | Qwen3-8B 保留 5% 時 RULER-4K：KV² 76.8、SnapKV 14.9（全量 96.5）（[Attic-KV](https://arxiv.org/html/2610.12133v2)） | 題型不符 |

### Token eviction 與預算分配：query-aware 是本賽的簡單模式

讀文獻時最重要的前提是評測協定。2025–2026 年多數 Qwen3 壓縮論文採 query-agnostic 協定，也就是先壓縮 context、之後才給問題，在那種設定下 SnapKV 類方法表現極差：Qwen3-8B 只保留 5% 時，SnapKV 在 RULER-4K 只剩 14.9（全量 96.5），最好的 rehearsal 類方法 KV² 也只有 76.8 ([Attic-KV](https://arxiv.org/html/2610.12133v2))。本賽則提供 prompt 最後 W 個 token 的 post-RoPE queries，並明示可用於 SnapKV 式的重要度估計〔規格〕，代表題目很可能位於 prompt 尾端，屬於 query-aware 設定（需本地確認）。一份配對預算稽核顯示，SnapKV 看得到問題時相對 trivial baseline 的平均差距由 −0.066 翻為 +0.132 ([Query-visibility audit](https://arxiv.org/html/2607.11942))；Llama-3.1-8B 上 SnapKV 在 2048 預算下也由 query-agnostic 的 42.86 回到 query-aware 的 49.09 ([Ada-KV](https://arxiv.org/html/2407.11550))。Query-agnostic 的排行榜因此不能直接搬來用。

在 query-aware 的 Qwen3-8B LongBench 上，SnapKV 每個 head-layer 保留 128 個 token 時為 FullKV 的 **86.3%**、256 個時為 **92.7%**，只多等一個 decode step 再驅逐的 DeferKV 在 256 時達 **95.4%** ([DeferKV](https://arxiv.org/html/2610.06286))。另一篇在 128 預算下的比較中（FullKV 46.17），SnapKV 為 38.33（83.0%）、AdaKV 38.47、CAKE 39.14、CriticalKV 39.15，跨層跨 head 全域 top-K 的 LaProx 達 41.57（**90.0%**），但該文也指出 AdaKV 與 CriticalKV 的 heuristic 在 Qwen3 的 256–1024 預算下反而可能退步 ([LaProx](https://arxiv.org/html/2605.07234))。Llama-3.1-8B 上 Ada-SnapKV 要 512 才到 95.8%、1024 達 97.9% ([Ada-KV](https://arxiv.org/html/2407.11550))，HeadKV-R2 用離線 head 分數在 128 時保留 97.3%（6 個資料集子集）([HeadKV](https://arxiv.org/html/2410.19258))。研究團隊的判讀是：只靠 prompt 尾端 queries 的固定預算方法，要在 Qwen3-8B 上穩定超過 95% 大約需要每個 head 256–512 個 token；本賽的不分大小寫字串比對要求整段答案完整存活，比 LongBench 的 F1／ROUGE 更脆弱，實際需要的預算還會更高〔推論〕。各論文的 Qwen3-8B FullKV 基準從 46.17 到 49.77 不等，只能在同一篇內比較。

實作細節有直接證據可循。GQA 下應以 KV head 為單位計分：先對每個 query head 在 fp32 做 softmax，再對同組 4 個 head 取 max；ReSQue 發現改用 mean 會在 27 個設定中的 21 個降低準確率，差距不超過 1.1 分 ([ReSQue](https://arxiv.org/pdf/2611.41446))。乘上 value norm 很重要，FAS-KV 拿掉 value-norm 項後 RULER-4K 由 77.95 掉到 58.22 ([FAS-KV](https://arxiv.org/html/2611.40486v1))。SnapKV 的 kernel 5–7 pooling 讓相鄰 token 一起被保留 ([SnapKV](https://arxiv.org/html/2404.14469))，對必須逐字複製的答案片段是便宜的保險。預算分配屬二階效果：Ada-SnapKV 相對 SnapKV 在 Llama-3.1-8B 只多 0.32–0.96 分 ([Ada-KV](https://arxiv.org/html/2407.11550))，CAKE 的層級分配把 Llama2-7B 的 uniform 28.36 提升到 29.29 ([CAKE](https://arxiv.org/html/2503.12491))。Query-agnostic 的 scorer（KVzip、KV²、Expected Attention）把計算花在重建 context，而本賽只需要服務一個答案；需要訓練的 gate 也不適用：Fast KVzip 的 Qwen3-8B gate 高達 0.18 GB，超過 100 MiB 的 assets 上限 ([Fast KVzip](https://arxiv.org/html/2601.17668))，DuoAttention 要在 8 GPU 節點上訓練數小時 ([DuoAttention](https://arxiv.org/html/2410.10819))。

### Answer-aware lookahead：把「compress() 能跑模型」變成 oracle

文獻中最能撐住極小預算的，是用「回答時的 queries」而非只用 prompt 尾端 queries 計分的 lookahead 家族。DGE 先用完整 cache 生成 2 個答案 token，再用它們的 decode queries 選 token：Qwen2.5-7B 在每個 head 只留 32／64／128 個 token 時，LongBench 為 45.05／45.32／45.32（FullKV 45.54），同預算的 SnapKV 只有 31.56／36.77／39.98；NIAH 在 32 時 SnapKV 74.7、DGE **100.0**；歸因分析顯示約 94% 的增益來自「延後到有真實 decode query 才驅逐」([DGE](https://arxiv.org/html/2609.33334))，但 DGE 是單次實驗的 preprint。LookaheadKV 直接把「對模型自己 greedy 回應的注意力」定義為 ground-truth importance，在 Llama-3.1-8B、128 預算下 LongBench 47.72（SnapKV 43.50、FullKV 49.88），RULER-64K 為 69.45 對 39.64 ([LookaheadKV](https://arxiv.org/html/2603.10899v1))；LORE-KV 從凍結的目標模型取樣續寫，單一續寫就回收約 89% 的增益 ([LORE-KV](https://arxiv.org/abs/2610.07643))。最直接的證據來自 Attic-KV 的 oracle 實驗：只保留 5% 但確保答案所在 token 存活時得分 93.5，未壓縮為 94.7，只針對題目則只有 47.0 ([Attic-KV](https://arxiv.org/html/2610.12133v2))。

這些方法都在近似「真實未來回應的注意力」，而本賽的 `compress()` 可以用完整 cache 精確算出它，draft 與 target 的誤差為零；SpecKV 正好把較低的 draft 誤差連結到較高的下游分數 ([SpecKV](https://arxiv.org/html/2506.08373v3))。要注意的是，DGE 與 DeferKV 的前幾個答案 token 是用完整 cache 產生，本賽則可能所有答案 token 都在 decompress 後以壓縮 cache 產生（取決於 harness，見最後一節），文獻增益不能全額轉移〔推論〕。

逐題驗證補上這個缺口。研究團隊沒有找到任何已發表方法會逐題「用候選壓縮 cache 解碼 → 與完整 cache 輸出逐 token 比對 → 不符就加大預算」。最接近的是 DBudgetKV，以注意力輸出差異作為逐輸入的停止條件，其動機正是最佳預算隨任務差異極大：H2O 在 50% 預算下 NarrativeQA 保留 98% 以上，GSM8K 卻明顯下滑 ([DBudgetKV](https://arxiv.org/abs/2502.16886))。KVSculpt 以 pilot run 發現層間誤差可差 100 倍、同層兩個 KV head 可差 467 倍 ([KVSculpt](https://arxiv.org/abs/2603.27819))；QuantSpec 顯示 4-bit KV 草稿與完整模型的 greedy 接受率超過 90% ([QuantSpec](https://arxiv.org/abs/2502.10424))。在本賽中，greedy 解碼能逐 token 重現完整 cache 答案，若且唯若每個位置在 teacher forcing 下的 argmax 都相同，因此一次前向就能檢查整段答案〔推論〕。以 RTX 5090 的 1.792 TB/s 頻寬 ([TechPowerUp](https://techpowerup.com/gpu-specs/details.c4216)) 估算，小 cache 下一次檢查約 30–60 ms；以約 209.5 TFLOPS 的 BF16 算力 ([Puget Systems](https://pugetsystems.com/labs/articles/nvidia-geforce-rtx-5090-amp-5080-ai-review)) 估算，16k prefill 約 2.5–4 秒；整條「oracle 答案＋計分＋約 10–100 次驗證＋最終確認」約 10–20 秒，遠低於 60 秒〔推論〕。這個迴圈同時做到三件事：把全域預算換成逐題最小預算、守住 95 門檻、並讓隱藏測資的表現在構造上貼近未壓縮模型。

### 量化、VQ 與 entropy coding：4-bit 近乎免費，Qwen3 的 2-bit 成敗取決於格式

Qwen3-8B 有直接數據。2-bit 在 LongBench-E 上，key 依 channel 量化的 KIVI 保留 **96.8%**、OScaR 保留 **98.3%**，旋轉後依 token 量化 key 的 RotateKV 只剩 86.7%、QuaRot 81.0%，2.5-bit 的 TurboQuant+ 為 96.0% ([OScaR](https://arxiv.org/html/2605.19660v1))。改用 transformers QuantizedCache（HQQ）時，Qwen3-8B 4-bit 得 **89.3**（全量 90.0），2-bit 則崩到 **14.6** ([KVDiagnosis](https://arxiv.org/html/2608.09412))；VQ 方法 NOVA-KV 以每元素約 2.22 bits 在 16K NIAH 維持 98.7（BF16 99.4），同位元的 QuaRot 只剩 31.3 ([NOVA-KV](https://arxiv.org/html/2608.04074v1))。Qwen3-8B 的 2-bit 不是不能做，而是格式決定成敗：key 必須 per-channel，或改用 VQ。

與驅逐疊加時，量化的證據一致偏正面。固定位元組下「更多 token、更低精度」勝過「較少 token、全精度」：PyramidKV 在 1/16 預算的 RULER-8K 上，Llama-3-8B 由 16-bit 的 67.5 升到 8-bit 的 74.9、4-bit 的 82.2，而 128 token 的 NIAH 在 4-bit 下為 98.8、16-bit 為 98.9 ([More Tokens, Lower Precision](https://arxiv.org/html/2412.12706v2))。RDKV 把驅逐視為 0-bit 並統一做 rate-distortion 分配，在 Llama-3.1-8B、128 預算下 joint 得 47.43，純驅逐 42.53、純量化 39.06，FullKV 49.82 ([RDKV](https://arxiv.org/html/2605.08317v1))。Spend Bytes on Breadth 在 Qwen3-8B 上校準出的最佳位元寬是 KIVI 格式的 2-bit，而離線注意力誤差指標卻錯誤地偏好 4-bit ([Spend Bytes on Breadth](https://arxiv.org/html/2610.05685v2))，這支持用端到端驗證、而非重建誤差來選位元（但該文是 decode 階段的 CoT 設定）。KVQuant 的消融指出兩個便宜的修正：第一個 token 保持高精度讓 2-bit perplexity 由 8.47 降到 7.23，pre-RoPE 量化 key 讓 3-bit 由 7.05 降到 6.23 ([KVQuant](https://arxiv.org/html/2401.18079))。Key 應比 value 拿更多位元：Llama-3.1-8B 上 K4V2 的相對注意力輸出誤差為 0.453，K2V4 為 0.892 ([KVTuner](https://arxiv.org/html/2502.04420v5))；Qwen3 每個 KV head 服務 4 個 query head，key 誤差會被放大〔推論〕。若改存 pre-RoPE key 以利 per-channel 量化，就需要存位置，每個保留的 token-head 約 1.5–2 B，相對 4-bit 的 136 B 只多約 1–1.5%〔推論〕。

Sub-2-bit 的 VQ 在 Qwen3-8B 上尚未站穩：GSRQ 在 2-bit 保留 90.4%、1-bit 只剩 46.4% ([GSRQ](https://arxiv.org/html/2607.01065))，CommVQ-1 在 Llama-3.1-8B 的 LongBench 保留 93.5%、InfiniteBench 只有 75.5% ([CommVQ](https://arxiv.org/html/2506.18879))。Codebook 放得進 assets（例如每個 head 以 8-bit code 的 CQ 約 36 MiB），但需要離線校準與更長的開發時間〔推論〕。Metadata 與 entropy coding 則是穩定的小收益：每組 G 個元素附 fp16 scale＋zero 會增加 32/G bits，G=32 的「2-bit」KIVI 因此實際約 3 bits ([CommVQ](https://arxiv.org/html/2506.18879))；CacheGen 以 delta 加算術編碼比 8-bit 量化再小 3.5–4.3 倍 ([CacheGen](https://arxiv.org/abs/2310.07240))，但 TurboQuant 估計直接對 Lloyd-Max 索引做 entropy coding 只省約 5% ([TurboQuant](https://arxiv.org/html/2504.19874))。團隊在合成資料上初測，lzma 可把 2-bit packed codes 壓到原大小的 57.5–75%、4-bit 壓到 80–92%〔本地實測〕，真實 Qwen3 KV 的效果仍需量測。

### Low-rank、channel pruning、token merging 與跨層共享：極小預算下是二階或負收益

Low-rank 的證據在中等壓縮率下很漂亮，但前提與本賽不同。Qwen3-4B（與 Qwen3-8B 同為 36 層 × 8 KV head × 128 維）的 pre-RoPE key 只需 43 個方向即可解釋 90% 變異，value 需要 77 個，等向高斯為 103 ([SD-Cache](https://arxiv.org/html/2611.31265))；Qwen3-8B 上 AttSVD 在 50% cache 下 LongBench 與 dense 相同 ([AttSVD](https://arxiv.org/html/2610.06927))，PuzzleKV 以 32-token 分頁 SVD 在 RULER-16K 保留 99.3%（約 1.7×），係數改為 INT4 後約 5.3× 仍保留 98.7%，同壓縮率的全域 SVD 卻只剩約 84% ([PuzzleKV](https://arxiv.org/html/2608.23843))。更高倍數需要逐 token 可變 rank（VarRate 5× 保留 98–99%，3-bit 係數約 11×）([VarRate](https://arxiv.org/html/2607.15498)) 或跨層共享 basis（xKV 在 RULER-64K 以 8.03× 保留 96.3%）([xKV](https://arxiv.org/html/2503.18893))。問題在於這些數字都在保留大部分 token 的前提下取得：當每個 head 只留 64 個 token，逐題計算的 per-head basis（128 × r）就和係數（64 × r）一樣大，per-sample low-rank 幾乎沒有淨收益，只有放在 assets 的離線旋轉（每層每 head 的 K、V 各一個 128×128 矩陣，約 18.9 MB）是免費的〔推論〕。Channel pruning 是它的軸對齊特例：ThinK 以 query 驅動的分數剪掉 40% key channel，等於總 KV 少 20%，LLaMA-3-8B 分數由 40.10 變 40.55 ([ThinK](https://arxiv.org/html/2407.21018))；LeanK 的靜態 mask 可剪到 70% key channel，但 mask 需要短暫訓練 ([LeanK](https://arxiv.org/html/2508.02215v1))。這一類在本賽估計頂多再帶來 1.2–1.5×〔推論〕。

Token merging 在相同預算下通常輸給現代驅逐。GRKV 在 Llama-3.1-8B、10% 預算下量到 SnapKV 33.96，加上 CaM 降為 32.27、加上 D2O 降為 27.44，只有以 ridge 回歸讓保留的 K/V 重現完整 cache 注意力輸出的 GRKV 升到 34.58；RULER-16K 上 CaM 更把 27.44 拖到 18.19 ([GRKV](https://arxiv.org/html/2605.31105))。所以 merging 只值得以 least-squares refit 的形式出現。合併後所需的 log(n) 注意力偏置，可以用「decompress 把同一組 K/V 重複輸出 n 次」精確實現，因為 softmax 下 n 個相同 key 的質量正好是 n·exp(q·k)，壓縮物件裡只需多存一個小整數，而 L 只要不超過 seq_len 即可〔推論〕。

跨層共享在 Qwen3-8B 上已被證明有害：MiniCache 在 RULER-16K 只剩 **6.19**（全量 93.14）、LongBench 18.0 對 49.5，原因是相鄰層的 K/V 在 token 層級的 cosine 相似度近乎為零、只有子空間（CKA）相近 ([VFold](https://arxiv.org/html/2610.12338))。能運作的 VFold 把對齊矩陣折進 W_V／W_O，等於修改權重，違反規則；改成在 decompress 以 assets 裡的對齊矩陣還原，最多換到約 1.33×〔推論〕。AQUA-KV 以前一層預測下一層再量化殘差，2-bit 約等於 3-bit 的效果，在 Qwen2.5-7B 上約 2 bits 的 LongBench 與未壓縮相差不到 1%，但 Llama-3.2-3B 的 dense predictor 就要 162 MiB ([AQUA-KV](https://arxiv.org/html/2501.19392))；XQuant 改存 hidden state，但 Qwen3-8B 的 hidden state 是 4096 維，比每層 K+V 的 2048 維還大，且重建需要 W_k／W_v ([XQuant](https://arxiv.org/html/2508.10395))。Per-head 驅逐之後，各層保留的 token 本來就不同，跨層預測失去對齊對象，這整類不排入計畫〔推論〕。

### Hybrid 與 test-time 最佳化：文獻天花板約 27–50×，本賽的結構允許超越

已發表 hybrid 的天花板不高。LowRAM-EQ（low-rank key＋攤銷 value＋驅逐＋量化）在 Mistral 的 LongBench >10K 上以 **26.9×** 保留 94.5%，在同樣「保留 90% 以上」的切線下，單用驅逐只有 10.0×、單用量化 7.5× ([LowRAM](https://arxiv.org/html/2611.07025v1))；MiniKV 以 2-bit 加層級驅逐約 7×，保留 98.5% 以上 ([MiniKV](https://arxiv.org/html/2411.18077v3))。Attention Matching 以「保留部分真實 key＋NNLS 擬合的 per-key bias＋least-squares value」逐 head 重現注意力輸出，宣稱部分資料集可在數秒內達 50×；Qwen3-4B 在 LongBench v2 只留 1% cache 時得 61.7（全量 72.3、KVzip 17.0），60k context 的 NNLS 與 least-squares 擬合各只需約 2 秒 ([Attention Matching](https://arxiv.org/html/2602.16284))。研究團隊搜尋 2026 年文獻，沒有找到在 LongBench／RULER 上以 5% 以內損失達 50–100× 的 eviction＋quantization＋low-rank 組合。

Test-time 最佳化的合成 KV 壓縮率更高，但成本與規則風險都不適合本賽。Cartridges 以 self-study 蒸餾出比 ICL 省 38.6 倍記憶體的可訓練 KV，但 Llama-8B 每個 context 約需 8×H100 上 30 分鐘 ([Cartridges](https://arxiv.org/html/2506.06266v3))；Latent Compaction 在 RULER 32× 下保留 96.7%（KVzip+ 只有 40.0%），代價是每層 1,000 次加上端到端 1,000 次更新 ([Latent Compaction](https://arxiv.org/html/2610.20582))；Cramming 證明 Llama-3.1-8B 的單一輸入向量可承載 1,568 個 token ([Cramming](https://arxiv.org/html/2502.13063v3))。研究團隊估算，只為重現一段短答案而以 100–300 步 Adam 最佳化 1–64 個合成 token 的 KV，在 5090 上約 10–35 秒可行〔推論〕；但這樣的物件會退化成「答案的編碼」而非 context 的壓縮，低 margin 的過擬合 cache 一遇到評分端的數值差異就可能整段走偏，因此列為不採用。

本賽之所以能超越文獻天花板，是四個結構差異疊加：題目可見、每個 context 只需服務一個短答案、`compress()` 能逐題自驗，以及 Σ/Σ 的計分讓 16k 長樣本的高倍數直接主導總分〔推論〕。

## 依排名效益排序：先做「選擇＋驗證」，再乘上量化

### 十個方向的預期排名效益

排序依據是「對 Σ/Σ 壓縮率的乘數 × 在 95 門檻下守得住的機率 ÷ 三天內的工程量」。前兩名其實是同一條 pipeline 的兩半：selection 提供倍數，驗證把倍數安全地兌現。

| 排名 | 方向 | 對總壓縮率的作用〔推論〕 | 證據強度 | 主要風險 | 階段 |
|---|---|---|---|---|---|
| 1 | Query＋answer-aware per-head token selection（題目 queries＋full-cache greedy 答案 queries、GQA max、pooling、乘 ‖v‖、保留 sink） | 主乘數：k 由 1024 降到 32–128，單此一項在 bf16 下即 32–512× | 強（Qwen3-8B query-aware 數據、DGE／DeferKV／LookaheadKV） | 首 token 機制、字串比對對答案片段完整性很敏感 | P1–P3 |
| 2 | 逐題自我驗證＋預算搜尋（序列化 → decompress → teacher-forced、logit margin） | 把「為最難題設的全域預算」換成每題最小預算，估計 2–5×（依 dev set 分布而定）；同時守住 95 與隱藏 60 | 中（元件有文獻，組合為新） | 數值一致性、時間 | P2–P3 |
| 3 | 保留 K/V 的低位元量化（8 → 4-bit，再由驗證決定 K4/V2、3-bit、per-channel 2-bit K） | ×1.9（8-bit）、×3.8（4-bit）、×4.9（K4/V2）、×7.1（2-bit） | 強（4-bit）／中（2-bit） | Qwen3 純 scalar 2-bit 崩潰 | P1（8-bit）、P2（4-bit）、P4 |
| 4 | Head／layer 預算分配（每層正規化後全域 top-k、驗證驅動的逐層縮減、L≥1） | 1.2–2× | 中（Qwen3 上 heuristic 可能退步） | 過擬合 dev | P3 |
| 5 | 序列化衛生＋entropy coding（單一 blob、bit-packing、lzma） | 避免約 1% 的 per-tensor 開銷；lzma 再省 5–25% | 中（合成資料實測） | lzma 時間 | P1、P4 |
| 6 | Value least-squares refit＋duplicate-count bias（GRKV／AM） | 主要用來縮小困難題的 k，估計 1.2–2× | 中（多為 query-agnostic 證據） | 規則灰區、過擬合 | P4（選配） |
| 7 | 離線 PCA 旋轉／channel pruning（pre-RoPE，放 assets） | K 部分 1.2–1.5× | 中 | RoPE 反轉誤差、index 成本 | P4（選配） |
| 8 | Sub-2-bit VQ／codebook | 相對 4-bit 約 1.5–2×，Qwen3 未證實 | 弱 | 時間、校準 | 不排入 |
| 9 | 跨層共享／預測、傳統 token merging、query-agnostic scorer、trained gate | ≤1× 或負 | 強（負面證據） | — | 不做 |
| 10 | 梯度最佳化的合成 micro-KV | 可能 10³–10⁴× | 弱 | 規則 Tier B、脆弱 | 不做（除非主辦方書面同意） |

### 推薦 pipeline：真實 KV 子集＋量化＋逐題驗證

推薦的最終形態全部在 `compress()` 內完成；`decompress()` 只負責解包、反量化、依計數補齊並產生 per-head mask，不需要任何模型權重，也不呼叫任何子模組。

| 步驟 | 作法 | 16k 時間估計〔推論〕 |
|---|---|---|
| 0. 物件格式 | 回傳單一 uint8 tensor 或 bytes；struct header 記錄格式版本、每個 (layer, head) 的保留數（uint16）、位元設定；K/V codes 手動 bit-pack；scale 用 fp16 或 uint8 log-scale；最後整塊 lzma | <1 秒（lzma 約 0.1 秒/MB） |
| 1. Oracle 答案 | 以 kv 的前 seq_len−1 個位置建 DynamicCache，餵入最後一個 prompt token 取得 logits，greedy 解到結束 token 或上限；在每層 `q_norm` 註冊暫時 forward hook，自行套用對應位置的 RoPE 得到 post-RoPE 答案 queries；hook 在 finally 中移除 | 1–2 秒 |
| 2. 計分 | Probe＝題目段 queries（加大 `query_window` 或由 `observe_prefill` 切出題目 span）＋答案 queries（權重較高）；每個 query head 在 fp32 softmax，對 probe 取平均、對 GQA 的 4 個 head 取 max、max-pool（kernel 5–7）、乘 ‖v‖；強制保留 token 0 與最後數個 template token | <0.5 秒 |
| 3. 分配 | 每層正規化後做全域 top-N，每個 head 設下限；與「每層每 head 同 k」做 A/B | 可忽略 |
| 4. 量化 | K 在保留 token 上 per-channel、V per-token；起點 4-bit，sink 8-bit；後期試 K4/V2、3-bit、pre-RoPE K | 可忽略 |
| 5. 驗證與搜尋 | 每個候選實際走 serialize → deserialize → decompress → teacher-forced 前向，要求每個答案位置 argmax 相同且 top1−top2 logit margin ≥ δ；先二分搜尋 N，再逐層縮減與位元下探 | 3–15 秒（每次約 30–60 ms） |
| 6. 最終確認與退路 | 對選定物件做真正的逐 token incremental decode；失敗或 compress 已超過約 35 秒，就退回最後一個通過的較大候選；所有退路都量化，絕不回退 bf16 全量 | 1–2 秒 |

三個細節值得強調。其一，observation window 不要整段原樣保存，讓題目與 template token 也參與 top-k 競爭，只強制保留 token 0 與最後幾個 template token〔推論〕。其二，sink 與保底 token 用 8-bit 而非 bf16，省下的 144 KiB 在高倍數區是好幾個百分點。其三，`compress()` 內部的進階路徑整段包在 try/except 裡，出錯時改走已驗證過的簡單路徑（例如 SnapKV＋8-bit），並在 header 寫入格式標記讓 `decompress()` 分流；`decompress()` 本身必須極度簡單，因為那裡的錯誤無法回退。

### 目標壓縮率換算成每個 head 的 token 預算

下表把目標總壓縮率換算成「平均每題可花的位元組」與「各精度下每個 (layer, KV head) 平均可保留的 token 數 k」，假設測資長度平均 10k（4k–16k 均勻分布）且尚未計入 lzma〔推論〕。

| 目標總壓縮率 | 每題平均大小 | 8-bit 的 k | 4-bit 的 k | K4/V2 或 3-bit 的 k | 2-bit 的 k |
|---|---|---|---|---|---|
| 20× | 72 MiB | 993 | 1,928 | 2,521 | 3,641 |
| 50× | 28.8 MiB | 397 | 771 | 1,008 | 1,456 |
| 100× | 14.4 MiB | 199 | 386 | 504 | 728 |
| 200× | 7.2 MiB | 99 | 193 | 252 | 364 |
| 300× | 4.8 MiB | 66 | 129 | 168 | 243 |
| 500× | 2.9 MiB | 40 | 77 | 101 | 146 |
| 1000× | 1.44 MiB | 20 | 39 | 50 | 73 |

對照第二節的證據：只用 prompt queries 的固定預算 SnapKV 大約要 k≥512 才穩，在 4-bit 下約等於 75×；若 answer-aware 計分加逐題驗證讓中位數題目落在 DGE 報告的 k=32–128 區間，中位數題目本身就有 300–1000× 的空間，總壓縮率則由尾端決定〔推論〕。這就是把第二階段目標訂在 100–300×、最終目標訂在 300–800× 的理由。

### 尾端控制：一題 bf16 退路就能吃掉三分之二的倍數

第一節的例子顯示，29 題以 k=64、4-bit 通過時，只要 1 題退回 k=1024 的 bf16，總壓縮率就由約 602× 掉到約 202×。因此建議設定每題上限 k=1024、4-bit（約 38 MiB），觸頂仍未通過時優先出貨上限候選，而不是退到更大的 8-bit 或 bf16 物件〔推論〕。觸頂的題目多半是 multi-hop、聚合或答案較長的題型，救援手段應是 value refit、對該題提高 K 的位元，或改用不分大小寫的正規化字串比對作為驗證條件，而不是無上限地加大 k。壓縮程序以同一個 `KVCompressor` 實例依序處理所有測資，存在 `self` 的資料只是不會帶到還原程序〔規格〕，因此 `self` 可以跨題記錄已觸頂的題數：第一題觸頂時出貨上限候選，之後的觸頂題改出較大的量化退路，以免連續吃掉 0–1 題的餘裕〔推論〕。刻意對「看起來信心低」的題目少給預算則不建議，那是拿僅有的餘裕去賭。

## 三天九個繳交時段的分階段路線

第一件事是本地 harness，而且必須忠實到能預測官方結果。它要分成兩個程序：壓縮程序以 bf16 在 GPU 上載入 Qwen3-8B、呼叫 `KVCompressor(model, tokenizer)`、用 chat template（`enable_thinking=False`）建 prompt 並 prefill、逐層呼叫 `observe_prefill`、呼叫 `compress()`、以 `torch.save` 量測大小並檢查是否超過原始 2 倍；還原程序重新載入模型與 `__init__`，把權重換成空 tensor 並在所有子模組掛上會丟例外的 forward pre-hook，以模擬「呼叫即失敗」，再呼叫 `decompress()`、以 per-head mask 和從 seq_len 起算的位置做 greedy decode，並用不分大小寫的字串比對同時對照標準答案與未壓縮答案〔規格〕。Harness 也要逐題計時（含 prefill）、在每次呼叫後掃描所有模組與全域的殘留 hook、以 AST 檢查 import 白名單，並確認模板 identity compressor 得到約 100 分與 1.0×。Dev set 以公開長文本 QA 與合成任務自建 60–100 題 4k–16k 樣本（單／多文件 QA、NIAH、multi-key、variable tracking 類），切出不碰的 held-out，絕不使用比賽測資。同時在 5090（或同架構 GPU）上量測 16k prefill 時間、每 token decode 時間、每次驗證成本、峰值記憶體，以及 torch 2.11 下 `torch.save` 的固定開銷；團隊在 torch 2.14 的初測是單一 uint8 tensor 約為 numel＋1.6 KB，每多一個 tensor 約多 200–280 B〔本地實測〕。

| 階段 | 時間與繳交時段 | 內容 | 預期壓縮率〔推論〕 | 主要風險 | 驗證方式 |
|---|---|---|---|---|---|
| P0 本地基礎 | 12/11 上午 | 雙程序 harness、dev／held-out set、計時與記憶體量測、KV 統計（pre/post-RoPE、outlier channel、sink） | — | Harness 與官方不一致 | Identity compressor 約 100 分、1.0×；模擬權重清空與 hook 檢查 |
| P1 上榜 | 12/11 08–16 | 繳交 A：全量 KV 8-bit per-token（canary）；繳交 B：SnapKV（W 涵蓋題目）、每層每 head 同 k＝1024–2048、8-bit、無 mask；保留 1 次修正 | A 約 1.9×；B 約 10–20× | 介面誤解（形狀、位置、時間） | Dev 重現率接近 100%；16k 最壞時間 <20 秒 |
| P2 驗證迴圈 | 12/11 16–24、12/12 00–08（睡前交） | Oracle 答案與 query 擷取、answer-aware 計分、k ∈ {32, 64, 128, 256, 512, 1024} 階梯驗證、4-bit、時間守門、退路 | 100–300× | 首 token 機制、數值翻轉 | Dev 重現率、翻轉率、margin 分布、p99 時間 |
| P3 分配與搜尋 | 12/12 08–16、16–24 | Per-head mask（先過等價測試）、全域 top-k、二分搜尋、逐層縮減、sink 8-bit、GQA／pooling／‖v‖ 調整 | 200–500× | Qwen3 上分配 heuristic 退步、mask 語意 | Held-out A/B（位元組對重現率）；每時段交 2 個變體 |
| P4 位元與編碼 | 12/13 00–08、08–16 | 逐題位元搜尋（K4/V2、3-bit、per-channel 2-bit K、選配 pre-RoPE K）、lzma、選配 value refit＋duplicate count、尾端上限 | 300–800× | 超時、過擬合、規則灰區 | 16k 長答案壓力測試、held-out、時間 p99 |
| P5 凍結 | 12/13 16:00 前凍結，16–24 早段交件 | 以完整 dev＋held-out 重跑實際要交的檔案；最終繳交最晚約 20:00 | 維持 | 臨時修改引入錯誤 | 端到端重跑、hook 與 import 檢查 |

繳交策略有四個要點。第一，排行榜以各隊「最佳的及格繳交」排名〔規格〕，激進的變體本身不會拉低名次，但哪一份繳交會被拿去跑隱藏測資並未說明，因此每一份繳交都要當成可能的最終版，不要交只在公開題上成立的設定。第二，評分佇列一次只跑一份（先繳先評），每份的評分總時間上限為題數 × 60 秒（30 題即 30 分鐘，含兩次載入模型與 `__init__`）〔規格〕，截止前佇列可能壅塞，最終版最晚約 12/13 20:00 送出〔推論〕。第三，上傳檢查不過不計次，但語法錯誤、執行錯誤、殘留 hook、超時都計次〔規格〕，所以每個時段至少保留 1 次修正額度。第四，12/11 00–08 時段若已過，剩下 8 個時段最多 24 次，數量足夠，瓶頸在於每次評測回饋只有分數與錯誤行號，本地 harness 的保真度才是迭代速度的上限。

## 先在本地釐清的未知數與規則灰區

### 會改變設計的未知事項

| 未知事項 | 為何影響名次 | 確認方式 | 預設設計 |
|---|---|---|---|
| 第一個答案 token 如何產生：用完整 prefill 的 logits、重新餵入最後一個 prompt token，或 prefill 時少算最後一個 token | 決定驗證必須重現哪些位置；DGE／DeferKV 的增益是在「首 token 用完整 cache」下測得 | 無法看到 harness；在 `compress()` 內比較 kv 長度與 `input_ids` 長度做執行期分支；本地 harness 實作所有變體 | 驗證時要求所有可能變體皆通過 |
| `max_new_tokens`、停止條件、字串比對是完全相等還是包含 | 決定 oracle 答案長度、驗證成本與可放寬的程度 | Dev set 統計答案長度；兩種比對都計算 | 逐 token 重現到結束 token，設上限並受時間守門 |
| `info['context_length']` 的語意與題目位置 | 若標出 context 與題目的邊界，就能精準取得題目 span 的 queries | 以 chat template 建 prompt 比對；在 compress 內解析最後一個 user turn | 加大 `query_window` 或由 `observe_prefill` 切出題目 span |
| Harness 的 per-head mask 實作，以及 L≠seq_len 時 cache_position 與 position_ids 如何分離 | 驗證必須與官方 decode 等價 | 本地比較「mask 補位」與「實體刪除 token」的 logits 是否一致 | P1–P2 每層每 head 同 k、不用 mask；P3 才引入 mask |
| Batched teacher-forced 與 incremental decode 的數值差異 | Near-tie 翻轉會吃掉 0–1 題餘裕 | Dev set 量測翻轉率與 margin 分布 | Margin δ 約 0.5–2 nats，加最終 incremental 確認 |
| 16k 樣本的時間與記憶體（prefill、decode、每次驗證） | 任何一題超時讓整份繳交失敗 | 在 RTX 5090 上量 p99 | Compress 硬性時間守門約 35 秒 |
| 本地 GPU 是否為 RTX 5090 | Kernel、數值與時間外推 | — | 若不同，放大 margin 與時間餘裕 |
| Qwen3-8B 的 KV 統計（pre/post-RoPE 通道結構、outlier channel、sink、K/V 位元敏感度） | 決定量化軸與位元分配 | 用 hook 在 dev prompts 上量測 | Per-channel K、sink 8-bit、K 位元 ≥ V |
| 每題最小可通過 k 的分布 | 決定可達壓縮率與上限設定 | Dev set 掃描 | 上限 k=1024、4-bit |
| torch 2.11 下 `torch.save` 的固定開銷 | 只在極高壓縮率的小樣本才重要 | 實測單一 tensor 與 bytes | 單一 blob |
| 測資長度分布 | 影響總壓縮率 | 無法本地確認 | 以絕對預算設計，不依賴長度假設 |
| 隱藏測資使用哪份繳交、95 門檻是否套用在合併成績 | 過擬合與排名風險 | 詢問主辦方 | 每份繳交都當最終版 |

### 規則灰區與建議立場

規則明文允許在 `compress()` 中暫時註冊 hook 與執行模型，並禁止修改權重、在 `decompress()` 中執行模型或用權重運算、在 `self` 保存權重的 view、把 KV 資訊藏在量測範圍外、在 assets 放針對特定測資的資訊、讀取測資或標準答案，以及寫死答案〔規格〕。據此，各作法的風險分級與建議如下。

| 作法 | 相關規則 | 風險 | 建議立場 |
|---|---|---|---|
| Compress 內執行模型產生 full-cache greedy 答案並擷取 queries | 明文允許暫時 hook 與執行模型，結束前須移除 | 低（Tier A） | 採用；hook 放 try/finally，回傳前自檢 |
| Compress 內逐題解碼驗證、調整預算與位元 | 同上 | 低（Tier A） | 採用，為核心 |
| Compress 用 W_o、q_norm 等權重計分 | Compress 可使用模型；不得修改、不得在 self 存權重 view | 低 | 採用；只保存 `self.model` |
| Decompress 自行以 θ=1e6 計算 RoPE cos/sin | Decompress 不得執行模型或用權重運算，子模組被呼叫即失敗 | 低 | 採用，但不得呼叫模型的 rotary 子模組 |
| Assets 放以自有通用文字校準的 PCA、codebook、scale 表 | 明文以「用自己的校準文字訓練出的 codebook、投影矩陣」為例 | 低 | 可用 |
| Assets 放模型權重衍生物（k_norm 增益、W_k 的 SVD、預算好的 embedding KV） | 「不得使用模型權重運算」、assets 只能放通用參數 | 中（灰區） | 避免，改用資料校準統計 |
| Value least-squares refit＋duplicate-count 權重 | 無明文；物件仍是真實 context KV 的子集與修正 | 中（Tier A−／B） | P4 才用；目標必含題目 queries；保留真實 keys；先徵詢主辦方 |
| 梯度最佳化、專為重現答案的合成 micro-KV | 「不得寫死答案」的精神 | 高（Tier B） | 不採用 |
| 儲存答案 token 或文字、echo KV、decompress 依答案內容分支 | 「不得讀取測資或標準答案，也不得寫死答案」 | 極高（Tier C） | 絕不 |
| 刻意觸發錯誤，以回報行號探測 harness | 主辦方為避免測資外洩只顯示錯誤類型與行號 | 中（灰區） | 不採用；以執行期分支取代，必要時直接詢問主辦方 |
| 針對 30 題公開題調參 | 「請避免針對排行榜題目過度調整」 | 中 | 只在自建 dev／held-out 上調參 |
| 暫時註冊 attention function 或 monkeypatch forward | 殘留 hook（含全域）判失敗 | 實作風險 | 一律在 finally 還原，回傳前掃描檢查 |

整體立場是：只要壓縮物件是「真實 context KV 的子集、經量化與可解釋的修正」，並且由逐題驗證保證行為貼近未壓縮模型，就落在 Tier A；一旦物件的內容主要是為了讓模型吐出某個特定字串而被最佳化出來，就越過了「壓縮 KV」與「編碼答案」的界線，無論答案是否來自模型自己。

## 課程簡報帶來的調整

課程 lec8（KV cache 壓縮）列出的三個 training-free 家族（token eviction、quantization、low-rank），與主辦方介面一一對應：`observe_prefill` 對應 H2O 的累積注意力，`queries` 對應 SnapKV 的 observation window，每層不同的 L 對應 PyramidKV，per-head mask 對應 Ada-KV，assets.pt 對應 codebook 與投影矩陣〔課程〕〔規格〕。可以預期多數隊伍會在這個空間裡競爭；本報告的 answer-aware 計分加逐題驗證，正是在同一空間之上拉開差距的部分。簡報另外帶來四項具體調整，整體排序不變。

### 量化格式：把 TurboQuant 式 per-vector 量化列為主候選

lec8 介紹的 TurboQuant 作法是：先以一個共用的隨機旋轉 Π 把 outlier 攤平到所有 channel，使每個座標近似高斯；再用事先算好的 Lloyd-Max codebook（2-bit 的四個 level 約為 ±0.45σ、±1.51σ）量化；每個向量只存 b-bit 索引加一個 norm，不需要校準，也沒有 per-group metadata。簡報也指出實務上多半只用 MSE 版本、不加 QJL 那一個 bit，因為 QJL 的變異會被 softmax 放大；EDEN 則把 scale 調成最佳值而非固定為 norm，誤差更低〔課程〕。在 Qwen3-8B 上，TurboQuant+ 2.5-bit 保留 96.0%，KIVI 2-bit 保留 96.8% ([OScaR](https://arxiv.org/html/2605.19660v1))，兩者接近；但 KIVI 依 group 存 scale 與 zero-point，實際位元數較高。

本賽每個 head 只留幾十到幾百個 token，metadata 佔比因此放大，這是改列 TurboQuant 式格式的主要理由。以每個 (layer, head) 保留 k=64 個 token 為例〔推論〕：

| 格式 | 資料（4-bit／2-bit） | Metadata | 4-bit 時開銷 | 2-bit 時開銷 |
|---|---|---|---|---|
| K 依 channel（KIVI 式，fp16 scale＋zero，橫跨保留 token） | 4,096／2,048 B | 128 × 4 B = 512 B | 12.5% | 25% |
| V 依 token（fp16 scale＋zero） | 4,096／2,048 B | 64 × 4 B = 256 B | 6.3% | 12.5% |
| 旋轉＋Lloyd-Max，每向量一個 fp16 norm | 4,096／2,048 B | 64 × 2 B = 128 B | 3.1% | 6.3% |

建議把三種格式都做成可切換的 codec，由驗證迴圈端到端決定。另有兩個 lec5 的技巧可用〔課程〕：一是 VS-Quant 兩層 scale 與 MX 格式（E8M0，以 8-bit 2 的冪次作為共用 scale），可把 norm 或 scale 壓成 uint8；二是在低位元時，以 MSE 搜尋截斷範圍明顯優於 min-max。旋轉矩陣用 128×128 Hadamard（±1/√128，精確且不需要亂數），或直接存進 assets.pt，以符合 `__init__` 必須確定性的規則。

### 預算分配：用離線 profiling 的 head 分數取代逐題 heuristic

lec8 介紹的 DuoAttention 與 CompressKV（老師實驗室的工作）指出，attention head 分成兩類：只看 sink 與鄰近 token 的 streaming head，以及會抓取上下文相關資訊的 retrieval head。CompressKV 進一步定義 Semantic Retrieval Score 來找出會抓取答案相關內容的 head。簡報的講者備註說明，這些 head 分數由離線 profiling 得到，固定後可重用於同一 backbone 的不同輸入，不必逐題重算〔課程〕。

對本賽而言，36 × 8 個分數只有約 1 KB，可用自有的通用校準文字 profiling 後放進 assets.pt，屬於規則明文允許的通用參數。用法有三種：

- **streaming head**：只保留 sink 與極少數鄰近 token。
- **retrieval head**：分到大部分預算。
- **選 token 時的計分**：只採計 semantic retrieval head 的注意力（CompressKV 的核心主張）。

第二節提到 AdaKV、CriticalKV 這類逐題 heuristic 在 Qwen3 上可能退步 ([LaProx](https://arxiv.org/html/2605.07234))。靜態 head 分數是更穩定、成本更低的替代方案，最終的逐題預算仍由驗證迴圈決定。這一項排入 P3，與全域 top-k 做 A/B。

### 驗證迴圈：直接套用 speculative decoding 的驗證機制，並加上「首錯修補」

lec9 的 speculative decoding 驗證流程是：target model 一次前向平行檢查所有 draft token，保留相符的部分，在第一個不符處修正；greedy 之所以無損，是因為每個輸出只依賴它的前綴〔課程〕。本報告的驗證迴圈就是同一個機制：full-cache 的 oracle 答案扮演 draft，壓縮後的 cache 扮演 verifier，一次 teacher-forced 前向即可檢查整段答案。老師實驗室的 Dustin（ICML 2026）也是讓 target model 用壓縮後的 KV cache 做檢查，在長 context 下大幅加速〔課程〕，可作為「壓縮 KV 仍能重現 greedy token」的旁證。

由此衍生一個比「加倍預算」更省位元組的作法：**首錯修補**〔推論〕。驗證失敗時，取第一個不符位置的 oracle query，計算它在完整 cache 上的注意力，只為注意力輸出誤差最大的幾個 (layer, head) 補回缺少的 top token，再重新驗證，而不是全面放大 k。這一項排入 P2 後段或 P3。

### HachiWare 與不採用的方向

老師實驗室的 HachiWare 採雙分支：多數 head 走 eviction branch，semantic-critical 的 head 走 selective SVD。在 Llama-3.1-8B 的 RULER 64K 上，它以 16.04× 的儲存壓縮率達到 88.99，同表中 ShadowKV 只有 1.83×〔課程〕。在本賽的小 k 預算下，逐題 SVD 的 basis 和係數一樣大，因此不建議作為主路線；比較合理的用法是作為尾端工具，讓觸頂的困難題在 critical head 上改用 SVD 壓縮，而不是把 k 拉到上限〔推論〕。

另外，lec8 的「Selection」一頁明講，Quest 這類動態選取只減少執行時存取的 KV，不一定減少儲存的大小；ShadowKV 的 CPU offload 也屬此類〔課程〕。這類方法對本賽以位元組計算的指標沒有幫助，不必考慮。

## 結論

這場比賽實際量測的是「讓同一個模型重現同一個 greedy 答案所需的最小 context 描述長度」，所以真正的核心資產不是某個 codec，而是一個與官方 decode 數值等價的本地驗證器。有了它，eviction、量化與分配都變成在位元組上做搜尋；沒有它，任何激進設定都是在 0–1 題的餘裕上賭博。從位元組算術看，把 sub-2-bit VQ、low-rank 等精緻技巧全部做完頂多再換 1.5–2×，一個沒控制好的 bf16 退路卻能讓總壓縮率掉到三分之一；名次的槓桿在尾端，不在平均。

規則邊界與壓縮極限其實是同一條線：cache 越只保留「這個答案需要的東西」，就越接近「編碼答案」。留在「真實 KV 子集＋量化＋逐題驗證」這一側，既是規則上最安全的位置，也正好是對隱藏測資最穩健的位置，因為每一題的行為都由構造保證貼近未壓縮模型。Value refit 這類灰區手段，應等主辦方表態後才當作最後一哩的加成，而不是排名策略的基礎。
