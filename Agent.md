# Agent.md — KV Cache Compression Research & Evaluation Framework

## 1. Project Overview

### Competition

**KV Cache Compression Hackathon**

- Model: Qwen3-8B
- Competition period: 2026/12/11 – 2026/12/13
- Evaluation GPU: NVIDIA RTX 5090 (32 GB)
- Model precision: BF16
- Framework: PyTorch 2.11.0+cu128
- Python: 3.13.5
- Context length: 4K–16K tokens

### Project Objective

Develop a reproducible research and evaluation environment for KV Cache compression.

The project has two independent responsibilities:

1. Establish a comprehensive local evaluation framework.
2. Implement and reproduce state-of-the-art methods based on a separately maintained literature list.

The project must not assume or prescribe any particular compression algorithm in advance.

All algorithms must be implemented based on their original papers, official implementations, or clearly documented faithful reproductions.

### Overall Research Goal

Identify which existing methods can achieve the best trade-off between:

- KV Cache compression ratio.
- Language model answer performance.
- Numerical reconstruction quality.
- Computational efficiency.
- Robustness across different input conditions.

The final objective is to identify the best-performing methods under the actual competition evaluation protocol.

---

## 2. Project Architecture

The project must separate the evaluation infrastructure from individual algorithm implementations.

```text
kv-compression-research/
│
├── Agent.md
├── compress.py
├── assets.pt
│
├── framework/
│   ├── data_generator/
│   │   ├── generator.py
│   │   ├── distributions.py
│   │   ├── scenarios.py
│   │   └── edge_cases.py
│   │
│   ├── data_loader/
│   │   ├── prompt_loader.py
│   │   ├── kv_loader.py
│   │   └── dataset_manager.py
│   │
│   ├── evaluation/
│   │   ├── compression.py
│   │   ├── reconstruction.py
│   │   ├── numerical.py
│   │   ├── generation.py
│   │   ├── serialization.py
│   │   ├── runtime.py
│   │   └── robustness.py
│   │
│   ├── benchmark/
│   │   ├── benchmark_runner.py
│   │   ├── experiment_manager.py
│   │   └── report_generator.py
│   │
│   └── visualization/
│       ├── plots.py
│       └── dashboards.py
│
├── methods/
│   ├── registry.py
│   ├── adapters/
│   └── implementations/
│
├── literature/
│   ├── README.md
│   ├── papers/
│   └── reproduction_status.md
│
├── datasets/
│   ├── synthetic/
│   ├── calibration/
│   ├── validation/
│   └── test/
│
├── experiments/
│   ├── configs/
│   ├── results/
│   ├── logs/
│   └── reports/
│
├── tests/
│   ├── test_shapes.py
│   ├── test_edge_cases.py
│   ├── test_serialization.py
│   ├── test_process_isolation.py
│   └── test_runtime.py
│
└── submissions/
    ├── baseline/
    └── best/
```

The directory structure can be adjusted when necessary, but the separation between framework, methods, literature, and experiments must be preserved.

---

## 3. Research Workflow

The entire project follows this workflow:

```text
Literature Collection
        |
        v
Paper Understanding
        |
        v
Official Repository Inspection
        |
        v
Clone / Reproduction
        |
        v
Method Adapter
        |
        v
Local Evaluation Framework
        |
        v
Correctness Validation
        |
        v
Synthetic Benchmark
        |
        v
Real Qwen3-8B Evaluation
        |
        v
End-to-End Generation Evaluation
        |
        v
Performance Comparison
        |
        v
Reproduction Report
```

### Important Principles

- Do not implement an algorithm based on its name alone.
- Read the original paper before implementation.
- Inspect the official repository when available.
- Follow the original experimental configuration as closely as possible.
- Document every deviation from the original implementation.
- Use the same evaluation framework for all methods.
- Never invent experimental results.
- Preserve the original implementation and experimental configuration.

The literature list will be maintained separately and supplied to the agent when ready.

The agent must not independently decide which compression techniques to implement before receiving the designated literature list.

---

## 4. Phase I — Build the Evaluation Framework

This is the first development priority.

Before implementing individual research methods, establish a complete testing environment.

### 4.1 Synthetic KV Data Generator

Develop a generator capable of creating large numbers of KV Cache test samples.

The generator must support the structural properties of Qwen3-8B.

| Property           | Value   |
| ------------------ | ------- |
| Transformer Layers | 36      |
| Attention Heads    | 32      |
| KV Heads           | 8       |
| Head Dimension     | 128     |
| Hidden Dimension   | 4096    |
| Data Type          | BF16    |
| Context Length     | 4K–16K |

Each generated sample must contain:

- Key tensors.
- Value tensors.
- Query tensors.
- Context length metadata.
- Layer information.
- Head information.
- Reproducible random seed.

### 4.2 Data Generation Conditions

The framework should support configurable data distributions and structural properties.

Requirements:

- Normal numerical distributions.
- Non-uniform distributions.
- Heavy-tailed distributions.
- Sparse distributions.
- Correlated numerical structures.
- Different numerical scales.
- Outlier injection.
- Layer-dependent distributions.
- Head-dependent distributions.

These are synthetic testing conditions, not assumptions about the actual distribution of Qwen3-8B KV Cache.

The generator must support:

- Configurable sample count.
- Configurable sequence length.
- Configurable random seed.
- Configurable numerical distribution.
- Configurable layer/head properties.
- Batch generation.
- Dataset serialization and loading.

### 4.3 Large-Scale Testing

The initial target is:

- 10,000 synthetic test cases.
- Expandable to 100,000 cases.
- Reproducible test generation.
- Automated result collection.

The framework should avoid generating all large GPU tensors simultaneously.

Use batch generation and controlled memory management.

---

## 5. Phase II — Edge Case and Boundary Testing

Develop a dedicated test suite independent of individual methods.

### Sequence Length

Test:

- Minimum supported sequence length.
- Short sequences.
- Query window boundaries.
- 4K context.
- Intermediate context lengths.
- 16K context.
- Maximum supported context length.

### Numerical Conditions

Test:

- All-zero tensors.
- Constant-value tensors.
- Very small values.
- Large magnitude values.
- Outliers.
- Different numerical scales.
- NaN and Inf handling.

### Structural Conditions

Test:

- Different layer configurations.
- Different head configurations.
- Different retained lengths.
- Empty or minimal valid selections.
- Unequal head lengths.
- Mask correctness.
- Padding correctness.

### Serialization Conditions

Test:

- torch.save.
- torch.load.
- CPU serialization.
- CUDA restoration.
- Separate process execution.
- Reconstructed tensor shapes.
- Reconstructed tensor data types.

Every test must have a clear expected outcome.

A failed test must report:

- Test case ID.
- Random seed.
- Input configuration.
- Expected result.
- Actual result.
- Failure category.

---

## 6. Phase III — Standardized Evaluation Metrics

All methods must use the same evaluation implementation.

### 6.1 Compression Ratio

Follow the official competition definition:

Compression Ratio =

Sum of Original KV Cache Bytes / Sum of Serialized Compressed Object Bytes

Important:

- Measure actual serialized object size.
- Include metadata and auxiliary tensors.
- Do not estimate compression ratio from theoretical bit width.
- Use the same serialization process as the competition.
- Account for tensor copies during serialization.

### 6.2 Reconstruction Quality

Record:

- Mean Squared Error.
- Mean Absolute Error.
- Relative Reconstruction Error.
- Maximum Absolute Error.
- Cosine Similarity.
- Per-layer Reconstruction Error.
- Per-head Reconstruction Error.

These metrics are diagnostic measurements and must not be treated as direct substitutes for language model performance.

### 6.3 Model Output Quality

Evaluate the original and reconstructed KV Cache under identical generation settings.

Record:

- Generated answer.
- Answer correctness.
- Exact-match score.
- Original versus compressed answer agreement.
- Logits difference.
- Output distribution divergence.

### 6.4 Runtime and Resource Usage

Record:

- Compression runtime.
- Decompression runtime.
- Serialization runtime.
- End-to-end runtime.
- Peak GPU memory.
- CPU memory usage.
- Serialized object size.

All timing measurements must clearly identify which stages are included.

---

## 7. Phase IV — Real Qwen3-8B Calibration

Synthetic experiments are necessary but cannot establish actual answer performance.

The framework must support collecting real KV Cache data from Qwen3-8B.

### Requirements

1. Load the designated Qwen3-8B model.
2. Load the corresponding tokenizer.
3. Use the official competition chat template.
4. Disable thinking mode.
5. Generate real KV Cache.
6. Save paired input and KV information.
7. Record context length and sample metadata.
8. Preserve reproducibility.

### Dataset Categories

Build a diverse calibration dataset covering:

- Long-context question answering.
- Information retrieval.
- Multi-hop reasoning.
- Long document understanding.
- Summarization.
- Instruction following.
- Position-sensitive information retrieval.
- Different context lengths.

These categories are for evaluation coverage, not a replacement for the official hidden test distribution.

### Dataset Separation

Maintain separate datasets for:

- Development.
- Calibration.
- Validation.
- Final local test.

Do not use final test results to repeatedly tune experimental configurations.

Keep the original uncompressed model results as the reference baseline.

---

## 8. Phase V — Method Reproduction Infrastructure

This phase begins after the literature list is supplied.

The agent's responsibility is to reproduce designated methods, not invent a new method by default.

### 8.1 Paper Inspection

For each designated paper, inspect:

- Research objective.
- Main contribution.
- Model architecture.
- Input and output.
- Algorithm description.
- Mathematical formulation.
- Training requirements.
- Inference requirements.
- Evaluation datasets.
- Experimental configurations.
- Reported results.
- Limitations.

### 8.2 Repository Inspection

If an official repository exists:

1. Clone the official repository.
2. Record the repository URL.
3. Record the exact commit hash.
4. Inspect the implementation.
5. Identify required dependencies.
6. Identify model compatibility.
7. Identify dataset requirements.
8. Identify pretrained weights.
9. Determine which components are reusable.
10. Record any modifications.

Do not silently replace the official implementation with an unrelated implementation.

### 8.3 Reproduction Classification

Every method must be classified as one of:

| Classification            | Definition                                  |
| ------------------------- | ------------------------------------------- |
| Official Reproduction     | Official code and configuration reproduced  |
| Faithful Reimplementation | Reimplemented based on the original paper   |
| Adapted Implementation    | Modified to fit the competition interface   |
| Partial Reproduction      | Only part of the original method reproduced |
| Failed Reproduction       | Could not reproduce the intended behavior   |

Clearly document any differences between the original research environment and the competition environment.

### 8.4 Method Adapter

Every method must integrate with a common interface.

The evaluation framework should not depend on method-specific implementation details.

Each implementation must provide:

- Initialization.
- Input validation.
- Compression execution.
- Decompression execution.
- Output validation.
- Runtime reporting.
- Configuration management.

The adapter should translate the method's original implementation into the competition interface without changing its underlying algorithm unnecessarily.

### 8.5 Dependency Isolation

Research repositories may require packages unavailable in the competition environment.

Maintain two separate environments:

**Research Environment**

- Used for cloning and reproducing original implementations.
- May use additional dependencies.
- Used for reference experiments and comparisons.

**Competition Environment**

- Uses only the officially permitted packages.
- Must satisfy all import restrictions.
- Must execute offline.
- Must produce the required `compress.py` and optional `assets.pt`.

Any method intended for submission must be ported and independently validated in the competition environment.

---

## 9. Phase VI — Unified Benchmark

All reproduced methods must go through the same benchmark runner.

### Evaluation Protocol

For each method:

1. Load the same model checkpoint.
2. Load the same tokenizer.
3. Use the same input samples.
4. Use the same context lengths.
5. Apply the method.
6. Serialize the compressed representation.
7. Measure actual serialized bytes.
8. Restore KV Cache in a separate process.
9. Run identical greedy decoding.
10. Evaluate the generated answers.
11. Record resource usage.
12. Generate a comparison report.

### Fair Comparison Rules

- Use identical input samples.
- Use identical model weights.
- Use identical generation settings.
- Use identical answer evaluation rules.
- Use identical serialization measurement.
- Keep random seeds controlled.
- Separate tuning data from final evaluation data.
- Record all deviations.

Methods must not receive additional information unavailable to other methods unless it is explicitly part of the original method and allowed by the competition interface.

---

## 10. Phase VII — Experiment Management

Every experiment must be reproducible.

Each experiment must record:

| Field             | Description                       |
| ----------------- | --------------------------------- |
| Experiment ID     | Unique identifier                 |
| Method            | Method name                       |
| Paper             | Original paper reference          |
| Repository        | Source repository                 |
| Commit            | Exact commit hash                 |
| Configuration     | Complete experiment configuration |
| Model             | Model checkpoint                  |
| Dataset           | Dataset version                   |
| Seed              | Random seed                       |
| Compression Ratio | Measured ratio                    |
| Performance       | Measured performance              |
| Runtime           | Execution time                    |
| GPU Memory        | Peak memory                       |
| Status            | Success / Failure                 |

### Results Management

Never overwrite previous experiment results.

Every experiment should create an independent result record.

Maintain:

- Raw results.
- Aggregated results.
- Configuration files.
- Execution logs.
- Error reports.
- Visualization outputs.

---

## 11. Competition Evaluation and Ranking

The local framework must reproduce the official evaluation rules.

### Official Performance

Performance is calculated as:

Performance =

100 × Sum of Compressed Method Question Scores / Sum of Uncompressed Baseline Question Scores

Each question receives a score between 0 and 1 based on case-insensitive string matching.

### Ranking Rules

1. Performance below 95 is not eligible for ranking.
2. Eligible submissions are ranked by compression ratio.
3. Compression ratio is compared to two decimal places.
4. If compression ratios are equal, higher Performance ranks first.
5. Each team is ranked using its best qualifying submission.
6. General and resource-constrained groups participate in the same overall ranking.

### Optimization Objective

Maximize compression ratio subject to:

- Performance >= 95.
- Runtime <= 60 seconds per sample.
- Serialized size <= 2× original KV Cache size.
- assets.pt <= 100 MiB.
- All interface and competition restrictions satisfied.

The framework must distinguish between:

- Local synthetic benchmark results.
- Local real-model results.
- Official leaderboard results.

Never present local results as official competition results.

---

## 12. Final Deliverables

The project should eventually produce the following deliverables.

### A. Evaluation Infrastructure

- Synthetic data generator.
- Edge case test suite.
- Real KV Cache collection pipeline.
- Unified evaluation runner.
- Serialization validation.
- Performance evaluation.
- Runtime and memory profiling.
- Automated report generation.

### B. Literature Reproduction

For every designated paper:

- Original paper reference.
- Official repository reference.
- Reproduction notes.
- Source code.
- Method adapter.
- Experimental configuration.
- Validation results.
- Reproduction status.

### C. Comparison Reports

Generate standardized reports comparing all reproduced methods.

Required outputs:

- Compression ratio comparison.
- Performance comparison.
- Compression-performance Pareto frontier.
- Reconstruction quality comparison.
- Runtime comparison.
- GPU memory comparison.
- Context-length robustness.
- Layer-wise and head-wise analysis where applicable.

### D. Competition Submission

- Valid compress.py.
- Optional assets.pt.
- Competition environment validation.
- Serialization validation.
- Process isolation validation.
- Final submission record.

---

## 13. Agent Operating Rules

### Rule 1 — Do Not Prescribe Algorithms

Do not independently introduce or select compression algorithms before receiving the designated literature list.

Do not assume a particular technique is the preferred solution.

### Rule 2 — Framework First

Prioritize the evaluation infrastructure before implementing individual methods.

The framework should remain reusable as new papers are added.

### Rule 3 — Reproduction Fidelity

Follow the original paper and official implementation as closely as possible.

Document all changes.

Never describe an adapted implementation as an exact reproduction.

### Rule 4 — Unified Evaluation

All methods must be evaluated using the same standardized protocol.

Do not create method-specific evaluation criteria that make comparisons unfair.

### Rule 5 — No Fabricated Results

All results must come from actual experiments.

Clearly distinguish theoretical estimates, synthetic experiments, real-model experiments, and official competition results.

### Rule 6 — Reproducibility

Every experiment must have:

- Fixed configuration.
- Recorded random seed.
- Versioned implementation.
- Recorded model checkpoint.
- Recorded dataset version.
- Reproducible execution command.

### Rule 7 — Competition Compliance

Any method intended for submission must be validated against all competition rules.

Research-environment compatibility does not imply competition-environment compatibility.

### Rule 8 — Preserve Implementations

Keep original cloned repositories separate from modified implementations.

Do not overwrite upstream source code.

Use version control and preserve the best validated submission.

---

## 14. Immediate Development Priorities

The initial tasks are strictly limited to building the evaluation infrastructure.

### Task 1: Project Initialization

- Create the directory structure.
- Establish environment configuration.
- Establish experiment configuration format.
- Establish logging and result storage.

### Task 2: Synthetic Data Generator

- Generate Qwen3-8B-shaped KV tensors.
- Support configurable context lengths.
- Support configurable numerical distributions.
- Support reproducible random seeds.
- Support large-scale batch generation.

### Task 3: Evaluation Framework

- Implement serialization measurement.
- Implement tensor reconstruction measurements.
- Implement output validation.
- Implement runtime profiling.
- Implement automated result aggregation.

### Task 4: Real Model Integration

- Load Qwen3-8B.
- Collect real KV Cache.
- Preserve baseline generation outputs.
- Support independent compression and decompression processes.

### Task 5: Framework Validation

- Run edge case tests.
- Run process isolation tests.
- Validate serialization.
- Validate output shapes.
- Validate reproducibility.
- Generate the first benchmark report.

**Do not start implementing individual compression methods until the evaluation framework is sufficiently validated and the separate literature list has been provided.**

---

## 15. Project Success Criteria

The project is considered ready for research implementation when:

1. It can generate at least 10,000 reproducible synthetic test cases.
2. It can validate the competition KV Cache interface.
3. It can test serialization across independent processes.
4. It can collect actual Qwen3-8B KV Cache.
5. It can compare compressed and uncompressed generation.
6. It can measure actual serialized compression ratios.
7. It can automatically produce standardized experiment reports.
8. It can integrate additional research methods without modifying the core evaluation framework.

**Final Principle: Build the evaluation infrastructure first. Reproduce research methods second. Compare all methods under identical conditions. Select the best validated implementation based on actual experimental evidence.**

---

## 16. 目錄職責分工

- `Agent.md`：只負責規範研究流程、工程架構與評估標準。
- `literature/`：放置另外整理的 SOTA 論文清單。
- `methods/`：依照文獻逐一 Clone、Reproduce、Adapt。
- `framework/`：所有方法共用，不能因為某個方法而更改評分標準。

---

## 17. 四層評估架構

1. **Level 1 Tensor-level**(不需載入模型):shape/dtype、重建誤差、序列化大小、序列化來回、process isolation、edge cases。資料:synthetic KV。
2. **Level 2 Attention-level**(真實 KV + Query):Attention Output MSE、Attention KL、cosine、layer/head/token-position 誤差。其中 O = softmax(QK^T/√d)V 與壓縮後 Ô 比較。資料:Qwen3-8B 真實 prefill KV。
3. **Level 3 Model-level**(Qwen3-8B):perplexity、next-token accuracy、長上下文檢索、QA/摘要、推理、指令遵循。資料見 `literature/benchmarks.md`。
4. **Level 4 Competition-level**:嚴格走 compress() → 序列化 → 獨立 process decompress() → 生成 → 官方 Performance;記錄 end-to-end 延遲。

Synthetic KV 只用於 Level 1;其重建誤差不得推論模型品質。須另從 Qwen3-8B 蒐集真實 KV,比較合成與真實分布差異。

每次實驗須記錄:`serialized_bytes`、`original_kv_bytes`、`compression_ratio`、`compress_latency`、`serialization_latency`、`decompress_latency`、`end_to_end_latency`、`generation_quality`、`official_performance`。

文獻追蹤見 `literature/registry.md`(未驗證草稿);外部 benchmark 與競賽協定的差異見 `literature/benchmarks.md`。

---

## 18. 組員本地測試流程（各自在自己電腦跑同一套評估）

**原則**：評估框架放在 repo 裡，所有人 `git pull` 後在**自己的電腦**用**同一套 benchmark**測自己的方法，再把結果 JSON push 回來彙整排名。
沒有上傳伺服器；你的程式只在你自己的機器上執行。結果是**本地成績，非官方**。

### 18.1 一次性環境設定
```bash
git pull
scripts/setup_env.sh          # 建 .venv(Python 3.13 + torch 2.11.0+cu128)、下載 Qwen3-8B(~16 GB) 與 RULER 4K(~25 MB)
# 沒有 NVIDIA GPU：scripts/setup_env.sh --cpu（跑 8B 模型會非常慢，需要約 20 GB RAM）
```
需求：Linux/macOS（Windows 請用 WSL）、`uv`、約 20 GB 磁碟、網路。GPU 空閒顯存 ≥ 22 GiB 時整個模型放 GPU，
不足時自動把剩餘層 offload 到 CPU（數值不變，只是變慢）；可用 `--max-gpu-gib N` 手動指定。

### 18.2 放自己的方法並測試
```
submissions/<你的方法名>/compress.py    # 必須：class KVCompressor，__init__(model, tokenizer)、compress(kv, queries, info)、decompress(compressed)
submissions/<你的方法名>/assets.pt      # 選填（≤100 MiB），與 compress.py 同目錄
```
```bash
scripts/test_method.sh submissions/<你的方法名>/compress.py --name <你的方法名> --author <你的名字>
#   --quick       只做 lint + 合成資料 smoke test（不載入 Qwen3-8B，幾秒完成，開發時先用這個）
#   --isolate     用 bubblewrap 沙箱跑你的程式（Linux，選用）
```
它會依序做：**(1) 比賽規則 lint**（import 白名單、介面）→ **(2) 合成資料 smoke test**（含獨立 process decompress）→
**(3) 真實 Qwen3-8B 基準**（目前為 RULER、4096、每任務 1 題共 13 題、生成上限 64 tokens；定義在 `framework/submission/benchmark_config.py`），
輸出 CR、Performance、是否合格（≥95）、Attention 誤差、最大端到端時間，並寫入 `leaderboard/local_<name>.json`。
已有的內建方法可用 `python submissions/build_submission.py <registry名稱>` 打包成單檔 `compress.py` 當範例。

### 18.3 彙整排名
```bash
git add leaderboard/local_<name>.json && git commit -m "result: <name>" && git push
git pull && scripts/compare_results.sh        # 合併所有人的結果；Performance≥95 才合格，依 CR（兩位小數）排序，同分比 Performance
```
只有 `bench` 欄位相同的結果可以比較；不同 benchmark 的結果會分開列出，不能互比。

### 18.4 公平性規則（務必遵守）
1. **不得修改評分/評估程式**（`framework/evaluation/`、`framework/benchmark/`、`benchmark_config.py`、`dataset_adapters.py`）來讓自己的方法變好看。
   若發現框架 bug，另開 PR 說明；改了評分或題目就必須改 benchmark key，所有人重跑。
2. 所有人使用同一份題目、同一個模型（Qwen/Qwen3-8B BF16）、同一個貪婪解碼與評分函式。
3. **CR 與 Performance 可跨機器比較；延遲欄位不行**（GPU/CPU/offload 不同）。比賽的 60 秒限制請以官方機器（RTX 5090）為準，這裡只作粗略參考。
4. 目前評分函式是官方「不分大小寫字串比對」的**替代實作**（RULER 的 all/part 比對），官方確切規則公布後只改 `framework/evaluation/generation.py::score_answer`，所有人重跑。
5. 題數少（13 題），Performance 的最小單位約 7.7 分，接近 95 的結果請視為不確定；正式選型前需用更多題（`--lengths 4096 8192 16384`、LongBench）重跑。
6. 回報結果時誠實標示：本地結果、合成資料結果、官方榜單結果三者不得混稱。

### 18.5 比賽繳交物
最終只需要 **`compress.py`**（必須，單檔、僅用比賽允許的套件、離線可執行）與選填的 **`assets.pt`**。
`framework/submission/policy.py::ALLOWED_IMPORTS` 是 import 白名單的**暫定值**，請依官方允許套件修改。

---

## 19. 搜尋方向與解法探索流程（2026-12 更新；取代 Rule 1 中「等待指定文獻清單」的限制）

### 19.1 每個新解法都要走這個流程（不可跳步）
1. **找來源**：課程投影片（`EAI_lec8_KV.pptx` 等）、arXiv/HF papers、GitHub 搜尋；優先 **2026 年的 SOTA**。
2. **先看它在公開 benchmark 上是否真的贏**：讀論文全文，找 RULER / LongBench 的 *壓縮率 vs 準確率* 表，並看它是否在 Qwen3-8B 或 4K–16K 長度測過；
   在論文自己的比較表裡輸給別人的不實作（`literature/reproduction_status.md` 記錄決策與證據）。
3. **找官方 repo**（`methods/upstream/repos.tsv` + `scripts/fetch_upstream.sh`，固定 commit）；沒有官方才自行復刻並標 Faithful/Adapted。
4. **接進 registry**（`methods/registry.py`，官方程式碼走 `methods/adapters/`），用 `framework.benchmark.real_runner` 在 **同一份 RULER 設定**（4K/8K/16K，`--cap-new-tokens 64`）跑，
   與目前最佳（`submissions/candidates/*` 資料夾名後的 `{CR}_{Performance}`）比；樣本數要足夠（Performance 在 95 附近要多跑題目）。
5. 贏了才進 `submissions/candidates/<name>/`（`compress.py` + 選用 `assets.pt` + 空的 `{CR}_{Performance}` 標記檔），最佳者放 `submissions/vN/`。

### 19.2 比賽介面的實際規格（已確認，影響解法空間）
- `class KVCompressor` 必須是 **compress.py 頂層靜態類別**（有 `__init__/compress/decompress`），動態指派會被拒絕。
- `decompress()` 每層可回傳 **較短的 L（1 ≤ L ≤ seq_len）**，也可附 `mask [1,8,L]`（讓每個 head 保留不同數量，如 Ada-KV）。**不需要 zero-fill**；新 token 的位置編碼沿用原位置。
  本框架已支援（`kv_loader.generate_from_compressed`；registry 以 `exact=True` 啟用）。
- 可選 `observe_prefill(layer_idx, hidden_states, queries, keys, values)`：prefill 時看到**完整 query/hidden**，可累積 H2O / KVzip 式的完整注意力統計；目前我們的方法尚未使用。
- 可選 `assets.pt`（≤100 MiB，預訓練固定參數，如 PCA/codebook/gate）；compress 與 decompress 在不同程序，decompress 只能用序列化物件 + `__init__` 參數，**不可用模型權重運算**。
- 每 8 小時 3 次繳交；評分流程出錯仍計次 → 上傳前先本機跑完。

### 19.3 目前的搜尋方向（依價值排序，狀態以 `literature/reproduction_status.md` 為準）
| 方向 | 代表工作 | 為何值得 | 狀態 |
|---|---|---|---|
| 量化 + token 選擇混合 | SnapKV/PyramidKV(官方) + KIVI | 目前 4K/8K 最佳（CR≈8–11，Perf≈95–100） | v1 已繳交設定 |
| 真正的 eviction（變長輸出，不 zero-fill） | 比賽介面支援 | 去掉零向量稀釋注意力，同壓縮率下準確率更高（4K 初測 r40：84.9→88.0） | 已實作 `*_ex` 變體，擴大驗證中 |
| 跨層低秩（SVD） | **xKV (ICML'26, 官方 abdelfattah-lab/xKV)**、Palu、ShadowKV、HachiWare | 論文宣稱最高約 8× 且不掉準；可再對 latent 量化 | 已實作演算法（`methods/lib/xkv.py`），評估中 |
| head 異質性 / 逐 head 預算 | DuoAttention、CompressKV、Ada-KV | 用 mask 讓各 head 保留不同數量；官方 repo 已 clone（CompressKV repo 已被 GitHub 停用） | 待做 |
| 旋轉＋固定 codebook 量化 | TurboQuant、OSCAR、KVarN、SealKV | 無 metadata、2-bit 精度；但 SealKV/TurboQuant 在 Qwen3-8B RULER 的報告顯示 TurboQuant 崩壞、SealKV 需 H100 kernel（純 PyTorch 版記憶體爆） | 降級；OSCAR/KVarN 待查 |
| 學習式 / query-agnostic eviction | KVzip、Fast KVzip、KVzap、TrimKV、RestoreKV | 2026 SOTA，需訓練 gate 或 hidden states → 可用 `observe_prefill` + `assets.pt` 實現 | 待評估可行性 |
| transform coding | KVTC (NVIDIA) | 論文 16–20× 且 RULER 近乎無損；無官方碼，需 PCA 校正 → `assets.pt` | 待復刻 |

### 19.4 規則更新
- 不再等待「指定文獻清單」：依 19.1 的證據法自行搜尋、取捨，但**每個取捨要寫進 reproduction_status.md**（來源、論文數據、決策）。
- 官方版本與自寫版本都要在同一協定下比；兩者差異在雜訊內時，以官方版本為準。
- 不得為了排名修改評分標準；本機 `score_answer` 是替代計分器，官方規則出來後只改 `framework/evaluation/generation.py`。
