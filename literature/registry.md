# Literature Registry

> **狀態:未驗證草稿。** 來源是使用者貼入的外部調查報告;年份、arXiv 編號、venue 均未逐篇核對,`TBD` 表示報告未提供。
> 本表只是追蹤清單,**不代表選擇或偏好任何方法**。實作哪些方法由使用者另行指定 (Agent.md Rule 1)。

欄位說明:Verified=是否已核對原論文/官方 repo;Compat=競賽相容性(能否在 compress.py 限制下、單一序列化物件、不改模型權重)。未評估一律 `TBD`。

每篇另需補:GQA 支援 / RoPE 處理 / 是否需 attention scores / 是否需完整 prefill / 是否需訓練或額外權重 / 是否需 calibration / 官方 repo + commit。


## Token Eviction/Selection

| ID | Title | Year | Core idea | Ref | Repo | Verified | Compat |
|---|---|---|---|---|---|---|---|
| P001 | H2O | 2023 | Heavy-hitter(累積 attention)保留 | arXiv 2306.14048 | TBD | no | TBD |
| P002 | StreamingLLM | 2023 | Attention sink + 近期 token | arXiv 2309.17453 | TBD | no | TBD |
| P003 | Scissorhands | 2023 | 重要性時間持續性 | arXiv 2305.17118 | TBD | no | TBD |
| P004 | TOVA | 2023/24 | 依 attention 淘汰低重要性 token | arXiv 2401.06104 | TBD | no | TBD |
| P005 | SnapKV | 2024 | 觀察窗口 attention 選 token | arXiv 2404.14469 | TBD | no | TBD |
| P006 | PyramidKV | 2024 | 逐層不同 budget | arXiv 2406.02069 | TBD | no | TBD |
| P007 | Ada-KV | 2024 | 逐 head 自適應 budget | arXiv 2407.11550 | TBD | no | TBD |
| P008 | Quest | 2024 | Key 區塊資訊動態檢索 | arXiv 2406.10774 | TBD | no | TBD |
| P009 | Keyformer | 2024 | attention 分數 + 選擇策略 | TBD | TBD | no | TBD |
| P010 | KV-Compress | 2024 | 逐 head 壓縮比 + 分頁 | arXiv 2410.00161 | TBD | no | TBD |
| P011 | RazorAttention | 2025 | retrieval heads 全保留,其餘局部 | ICLR 2025 | TBD | no | TBD |
| P012 | KVzip | 2025 | context reconstruction 估重要性(query-agnostic) | NeurIPS 2025 | TBD | no | TBD |
| P013 | Fast KVzip | 2026 | KVzip 開銷改善 | TBD | TBD | no | TBD |

## Quantization

| ID | Title | Year | Core idea | Ref | Repo | Verified | Compat |
|---|---|---|---|---|---|---|---|
| P014 | KVQuant | 2024 | per-channel K、pre-RoPE、非均勻量化 | arXiv 2401.18079 | TBD | no | TBD |
| P015 | KIVI | 2024 | K per-channel / V per-token 2-bit | arXiv 2402.02750 | TBD | no | TBD |
| P016 | WKVQuant | 2024 | 量化參數最佳化 loss | arXiv 2402.12016 | TBD | no | TBD |
| P017 | MiKV | 2024 | 混合精度 | arXiv 2402.18096 | TBD | no | TBD |
| P018 | IntactKV | 2024 | outlier token 保留高精度 | arXiv 2403.01241 | TBD | no | TBD |
| P019 | Atom | 2024 | serving 導向量化 | arXiv 2402.14848 | TBD | no | TBD |
| P020 | PolarQuant | 2025 | polar transformation 量化 | arXiv 2502.02617 | TBD | no | TBD |
| P021 | TurboQuant | 2025 | 旋轉 + 向量量化 | TBD(需查證) | TBD | no | TBD |

## Low-rank/Decomposition

| ID | Title | Year | Core idea | Ref | Repo | Verified | Compat |
|---|---|---|---|---|---|---|---|
| P022 | GEAR | 2024 | 低秩 + 殘差量化 | arXiv 2403.05527 | TBD | no | TBD |
| P023 | LCKV | TBD | 跨層 KV 共享表示 | TBD | TBD | no | TBD |

## Merging

| ID | Title | Year | Core idea | Ref | Repo | Verified | Compat |
|---|---|---|---|---|---|---|---|
| P024 | MiniCache | 2024 | 跨層 KV 合併 | arXiv 2405.14366 | TBD | no | TBD |
| P025 | KVMerger | 2024 | 相似 token KV 合併 | TBD | TBD | no | TBD |
| P026 | CaM | 2025? | KV 合併 | TBD | TBD | no | TBD |

## Head/Layer Adaptive

| ID | Title | Year | Core idea | Ref | Repo | Verified | Compat |
|---|---|---|---|---|---|---|---|
| P027 | DuoAttention | TBD | retrieval vs streaming heads | TBD | TBD | no | TBD |
| P028 | FastGen | TBD | 依 head 行為選策略 | TBD | TBD | no | TBD |

## System/Offloading

| ID | Title | Year | Core idea | Ref | Repo | Verified | Compat |
|---|---|---|---|---|---|---|---|
| P029 | FlexGen | 2023 | GPU/CPU/Disk 配置 | arXiv 2303.06865 | TBD | no | TBD |
| P030 | InfiniGen | TBD | 動態載入/預取 | TBD | TBD | no | TBD |
| P031 | ShadowKV | TBD | CPU/GPU 協同 | TBD | TBD | no | TBD |
| P032 | PagedAttention(vLLM) | 2023 | 分頁管理 | arXiv 2309.06180 | TBD | no | TBD |
| P033 | CacheGen | TBD | KV 壓縮傳輸 | TBD | TBD | no | TBD |

## Surveys(閱讀入口)

- A Survey on LLM Acceleration based on KV Cache Management (arXiv 2412.19442); Awesome-KV-Cache-Management (TreeAI-Lab)
- Survey on KV Cache Compression Methods for LLM Inference (2026, DOI 10.7544/issn1000-1239.202550461)
- Rethinking KV Cache Compression Techniques for LLM Serving (MLSys 2025)

## 註記

- MQA/GQA 為模型架構設計,非對已生成 KV 的壓縮;需改模型/權重的方法可能不符競賽限制。
- Offloading 類通常不減少序列化大小,不等於有效壓縮。
