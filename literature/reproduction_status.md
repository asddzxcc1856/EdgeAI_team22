# Reproduction Status

Official repos cloned (shallow-pinned) under `methods/upstream/<name>/` via `scripts/fetch_upstream.sh` (gitignored; URL+commit tracked in `methods/upstream/repos.tsv` / `pins.tsv`).
URL provenance: *HF papers API* = repo linked from the paper's Hugging Face papers page; *git ls-remote*/*GitHub search* = author org / name match (not yet cross-checked against the paper PDF).
Classification per Agent.md 8.3. `Not started` = repo cloned, no adaptation yet. Own rewrites in `methods/lib` are **Adapted/Partial, not official** and are reported separately.

| name | paper | repo | commit | url provenance | classification |
|---|---|---|---|---|---|
| kivi | KIVI (arXiv 2402.02750) | https://github.com/jy-yuan/KIVI | `876b4d2d08` | HF papers API | Not started |
| kvquant | KVQuant (arXiv 2401.18079) | https://github.com/SqueezeAILab/KVQuant | `57a238357f` | git ls-remote (author org) | Not started |
| gear | GEAR (arXiv 2403.05527) | https://github.com/opengear-project/GEAR | `efe0bfe2b5` | git ls-remote (author org) | Not started |
| snapkv | SnapKV (arXiv 2404.14469) | https://github.com/FasterDecoding/SnapKV | `e216ddc84c` | HF papers API | Not started |
| kvcache-factory | PyramidKV (arXiv 2406.02069); also SnapKV/H2O/StreamingLLM/CAM impls | https://github.com/Zefan-Cai/KVCache-Factory | `68cd9551a6` | HF papers API | Not started |
| h2o | H2O (arXiv 2306.14048) | https://github.com/FMInference/H2O | `ac75c2a8a9` | HF papers API | Not started |
| streaming-llm | StreamingLLM (arXiv 2309.17453) | https://github.com/mit-han-lab/streaming-llm | `2e5042606d` | git ls-remote (author org) | Not started |
| tova | TOVA (arXiv 2401.06104) | https://github.com/schwartz-lab-nlp/tova | `9c7d09bfff` | HF papers API | Not started |
| quest | Quest (arXiv 2406.10774) | https://github.com/mit-han-lab/Quest | `01c1623bf9` | HF papers API | Not started |
| adakv | Ada-KV (arXiv 2407.11550) | https://github.com/FFY0/AdaKV | `04497abac4` | git ls-remote | Not started |
| keyformer | Keyformer (arXiv 2403.09054) | https://github.com/d-matrix-ai/keyformer-llm | `f327831056` | HF papers API | Not started |
| kvzip | KVzip (arXiv 2505.23416) | https://github.com/snu-mllab/KVzip | `5d8472975d` | HF papers API | Not started |
| fastkvzip | Fast KVzip (arXiv 2601.17668) | https://github.com/Janghyun1230/FastKVzip | `e04afaa600` | HF papers API | Not started |
| kvpress | NVIDIA KVPress (many presses incl. KVzip, SnapKV, StreamingLLM) | https://github.com/NVIDIA/kvpress | `0c91170274` | git ls-remote | Not started |
| duo-attention | DuoAttention (arXiv 2410.10819) | https://github.com/mit-han-lab/duo-attention | `fe93c314ae` | HF papers API | Not started |
| fastgen | FastGen (arXiv 2310.01801) | https://github.com/machilusz/fastgen | `fb707b6b88` | HF papers API | Not started |
| lckv | LCKV (arXiv 2405.10637) | https://github.com/whyNLP/LCKV | `dd21716b92` | HF papers API | Not started |
| intactkv | IntactKV (arXiv 2403.01241) | https://github.com/ruikangliu/IntactKV | `e9b841e935` | GitHub search | Not started |
| atom | Atom (arXiv 2310.19102 / MLSys24) | https://github.com/efeslab/Atom | `7e3618b1a7` | GitHub search | Not started |
| cam | CaM (ICML 2024) | https://github.com/zyxxmu/cam | `fc80e64f46` | GitHub search | Not started |
| shadowkv | ShadowKV (arXiv 2410.21465) | https://github.com/bytedance/ShadowKV | `e51904cdea` | HF papers API | Not started |
| infinigen | InfiniGen (arXiv 2406.19707) | https://github.com/snu-comparch/infinigen | `3754f52d13` | HF papers API | Not started |
| cachegen | CacheGen (arXiv 2310.07240) | https://github.com/UChi-JCL/CacheGen | `6bed34ca9d` | HF papers API | Not started |
| flexgen | FlexGen (arXiv 2303.06865) | https://github.com/FMInference/FlexGen | `004ffef82b` | git ls-remote | Not started |
| pitfalls-kv | The Pitfalls of KV Cache Compression (arXiv 2510.00231) | https://github.com/Itisalex2/pitfalls-of-kv-cache-compression | `73079e1b3b` | HF papers API | Not started |

Papers without a located official repo: MiniCache (only a third-party clean-room repo found), Scissorhands, KV-Compress, WKVQuant, MiKV,
PolarQuant, TurboQuant, KVMerger, RazorAttention (searched via HF papers API and GitHub search; none returned an official repo).
