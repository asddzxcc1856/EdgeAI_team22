# KV cache 壓縮：領域分類（只列領域，不選方法）

來源：課程 lec8、已讀論文與 related work、benchmark 論文。部分領域是我依文獻整理的，細節要再用論文確認。
比賽限制（影響能不能用）：prefill 已完成；compress 在一個程序、decompress 在另一個程序；
decompress 不能用模型權重；輸出 bytes 是 torch.save 後的大小；decompress 可回傳較短的 L 與 per-head mask；
可選 observe_prefill（看到完整 query / hidden）與 assets.pt（≤100 MiB）。

## A. 減少「保留多少 token」（token 維度）
A1. 靜態規則保留：sink + 最近視窗（StreamingLLM）。
A2. 注意力分數累積：H2O、TOVA、Keyformer（需完整注意力統計 → observe_prefill）。
A3. 觀察視窗投票：SnapKV、PyramidKV（只用最後 W 個 query）。
A4. query-agnostic 重建式：KVzip、Fast KVzip、KVzap（以「能否重建上下文」打分，常需訓練 gate）。
A5. 學習式保留/遺忘：TrimKV、RestoreKV（需訓練、可放 assets.pt）。
A6. 合併而非丟棄（token merging）：CaM 等，把被丟的 token 併入相近 token。
A7. 動態/檢索式選擇（Quest、InfiniGen、ShadowKV 的選擇部分）：多半依賴 decode 時的 query，**不適用靜態壓縮**，但其「分塊代表向量」想法可借用。

## B. 預算怎麼分配（跨層、跨 head）
B1. 跨層：PyramidKV、LCKV 類（不同層不同保留量）。
B2. 跨 head：Ada-KV、DuoAttention、CompressKV、RazorAttention（retrieval head vs streaming head）。
B3. 全域統一排序（TrimKV 的跨層分數可比）。
→ 比賽介面用「每層不同 L」與「per-head mask」直接支援。

## C. 降低「每個元素用幾個 bit」（精度維度）
C1. 均勻/非均勻純量量化：KIVI（K 按 channel、V 按 token）、KVQuant、Atom、IntactKV。
C2. 旋轉/正交化後量化：Hadamard、TurboQuant、OSCAR、KVarN、SealKV（RHT + trellis）、RoPE-aware 位元配置。
C3. 向量量化 / 碼本：CQ、PolarQuant、trellis-coded（SealKV）、LoopVQ。
C4. 混合精度：outlier 保留 fp16（KVQuant 的 dense-and-sparse）、sink/視窗保高精度、依重要度配 bit。
C5. 殘差補償：GEAR（量化 + 低秩 + 稀疏）。

## D. 降低「有效維度」（特徵維度）
D1. 單層低秩：Eigen Attention、Palu（投影到 latent）、LoRC。
D2. 跨層共享子空間：xKV（分組層 SVD）、MiniCache（層間插值）、CLA 類。
D3. head 維度裁剪：把 K 的不重要 channel 去掉（ThinK 等）。
D4. 架構層級（需重訓，**比賽無法用**）：MQA、GQA、MLA、跨層共享 KV。

## E. 去除冗餘 / 熵編碼（位元流維度）
E1. 變換編碼：PCA 去相關 + 自適應量化 + 熵編碼（KVTC）。
E2. 無損或近無損編碼：Huffman/ANS、delta 編碼（CacheGen 的 token 間 delta + 算術編碼）。
E3. 結構稀疏格式（block-sparse + 位圖）。
→ 比賽量的是 torch.save 位元組數，E 類是少數可以「不損失準確率就少存」的領域，值得獨立看。

## F. 重新計算 / 以模型換儲存
F1. 只存 hidden 再重算 KV（XKV/重算型、Palu 的 latent）：**decompress 不可用模型權重 → 不可用**。
F2. 預訓練的輔助參數（gate、PCA 基底、codebook）放 assets.pt：**可用**，但要小於 100 MiB。

## G. 與壓縮相關但不屬於比賽範圍
G1. 服務層：分頁（PagedAttention）、prefix cache、KV 卸載/傳輸（LMCache、FlexGen、CacheGen 的傳輸面）。
G2. kernel 層：融合解壓 attention（SealKV kernel、BitDecoding）。
G3. 長推理 decode 期壓縮（R-KV、TriAttention、BeaconKV）：本比賽是 prefill 後一次性壓縮，情境不同。
G4. 其他模態（video diffusion 的 KV 壓縮）。

## 領域與比賽的對應
| 領域 | 比賽可用 | 我們目前覆蓋 |
|---|---|---|
| A3 觀察視窗 | 是 | SnapKV/PyramidKV（官方+自寫） |
| A1 規則保留 | 是 | StreamingLLM（自寫，弱） |
| A2 累積注意力 | 是（observe_prefill） | 未做 |
| A4/A5 學習式 | 是（assets.pt） | 未做 |
| A6 合併 | 是 | 未做 |
| B1 跨層預算 | 是 | PyramidKV（官方 adapter 已驗證，初測無優勢） |
| B2 跨 head 預算 | 是（mask） | 未做 |
| C1 純量量化 | 是 | KIVI、token-wise（自寫） |
| C2 旋轉量化 | 是 | 未做（TurboQuant 在 Qwen3 的他人報告為崩壞） |
| C3 碼本/向量量化 | 是（assets.pt） | 未做 |
| C4 混合精度 | 是 | 部分（KIVI 殘差視窗） |
| C5 殘差補償 | 是 | GEAR（自寫） |
| D1 單層低秩 | 部分（無權重，只能對 KV 本身做 SVD） | 未做 |
| D2 跨層低秩 | 是 | xKV 演算法（自寫，4K 初測） |
| D3 channel 裁剪 | 是 | 未做 |
| E1/E2 熵編碼 | 是 | 未做（尚未檢查現有量化輸出的可壓縮性） |
| 混合（A × C × D × E） | 是 | SnapKV×KIVI（目前最佳） |

最大的未探索面：**E（熵編碼）、B2（per-head 預算）、C2/C3（旋轉與碼本）、A2/A4（用 observe_prefill 的完整注意力）**，
以及各領域之間的**正交組合**（選 token × 量化 × 低秩 × 熵編碼）。
