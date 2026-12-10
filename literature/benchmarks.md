# Benchmark / Dataset 候選

> 未驗證草稿,來源為使用者貼入報告。這些**不是**競賽評估協定,只是可轉接到 Qwen3-8B 的資料來源。

## 資料集/任務
LongBench、Needle-in-a-Haystack、RULER、InfiniteBench、L-Eval、PG-19、WikiText-2/103、C4、GSM8K、IFEval、Multi-Instruction Prompting、Passkey Retrieval。
(報告指出:僅測 QA/Needle 會漏掉指令遵循退化 → 需含 IFEval/多指令。)

## 既有專案(僅供參考,需自行核對)
- longctx_bench (EMNLP Findings 2024, henryzhongsc/longctx_bench):LongBench + NIAH 工作台
- NVIDIA KVPress:press/dataset registry,含 LongBench、RULER、ZeroScrolls、InfiniteBench、NIAH
- giankev/KV_Cache-Compression-Benchmark:Qwen2.5-3B,passkey、WikiText-2 ppl
- lijuliana/KV-Cache-Benchmark:strict byte accounting、Pareto
- The Pitfalls of KV Cache Compression (2026);Benchmarking KV-Cache Optimizations (arXiv 2607.05399)

這些與競賽不同處:理論壓縮率 vs 實際 torch.save bytes、同 process restore vs 獨立 process、無 60 秒限制、可改模型/額外依賴。
