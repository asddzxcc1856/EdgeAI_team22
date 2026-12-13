# TC200 Key Plus · Qwen3-8B KV cache 壓縮

**2026-12-13 即時排行榜回報為 252.05×，Performance 95.17。** 高於 95 門檻 0.17 分。這是隊員送評後回報的成績，尚無隱藏測試結果。

[完整演算法與論文](METHOD.md) · [提交原始碼](compress.py) · [75 題配對資料](paired.csv) · [重算與檔案檢查](verify.py) · [單題實測](demo.py)

Key Plus 在壓縮時只看到文章和前置指令。它先辨識內容結構，再決定哪些位置值得保留、每個向量值得用多少位元。一般文章以 **8,192 tokens** 為界。短文保留 Precision 的 K 預算，長文使用原始 TC200 的 K/V 預算。表格和稀疏欄位沿用 Precision。所有路徑都額外無損壓縮輔助資料。

## 正式結果與取捨

| 送評版本 | 壓縮倍率 | Performance | 達到 95 |
|---|---:|---:|:---:|
| [Jerry sub14](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/submissions/sub14_tcpc_un16_hbkv/compress.py) | 88.30× | 96.91 | 是 |
| [TC200](../tc200/) | 306.73× | 93.74 | 否 |
| TC95b | 259.89× | 93.74 | 否 |
| TC200 Precision | 180.30× | 97.83 | 是 |
| **TC200 Key Plus** | **252.05×** | **95.17** | **是** |

相較 Precision，倍率提高 **39.79%**，Performance 降低 **2.66 分**。若兩次原始 KV 總量相同，壓縮後總位元組約減少 **28.47%**。從正式總分無法推知哪一題失分。下文的 Key 是本機中間版本，沒有把 Key Plus 的官方成績套用到它。

## 取得可執行的兩個檔案

在 `fwnt` 分支的儲存庫根目錄操作。沿用 Jerry 分支同一份 [assets.pt](https://github.com/asddzxcc1856/EdgeAI_team22/blob/ec184219e54abc730baf5eddb444e4df6d684115/methods/tcpc/assets.pt)，固定在 commit `ec184219e54abc730baf5eddb444e4df6d684115`。此目錄透過工具取回資產，避免把 95 MB 的二進位檔重複放入版本庫。

```bash
cd submissions/tc200_key_plus
python3 verify.py                   # Python >= 3.11，離線核對程式並重算表格
python3 verify.py --fetch           # 從固定的 GitHub 版本取回資產並驗證
```

已有相同資產時，可用 `python3 verify.py --asset /path/to/assets.pt` 取代下載。工具會先驗證大小與 SHA-256，拒絕覆寫現有檔案。如果電腦上的 Git 已抓過 Jerry 分支，也可以用 `git show ec184219e54abc730baf5eddb444e4df6d684115:methods/tcpc/assets.pt` 讀取相同內容。

**送評只取下面兩個檔案，放在同一目錄。** 其餘檔案供組員閱讀、重算和測試。下載與驗證工具不在提交程式內執行。

| 檔案 | bytes | SHA-256 |
|---|---:|---|
| `compress.py` | 58,556 | `03cec8e788449b72e4c2d0ea36723518e4f5d8bdca062de9858a0c4ce524fc03` |
| `assets.pt` | 95,021,055 | `cfde6745c9adcb8877b3a69c283e7e919e9b36f7079bac56f044990355b3a779` |

## 跑一題完整範例

本機版本為 Python 3.13.5、PyTorch 2.11.0+cu128、Triton 3.6.0、Transformers 4.57.6、Accelerate 1.16.0、NumPy 2.5.5。使用 Linux 或 WSL、支援 bf16 的 NVIDIA GPU 與 [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)。環境設定見 [團隊說明第 18 節](../../Agent.md)。下列指令在本目錄執行，假設儲存庫根目錄有 `.venv` 且模型已在本機快取。

```bash
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
../../.venv/bin/python demo.py --gpu-gib 10
```

`--gpu-gib` 指模型權重的 GPU 配額，另需保留 KV 及計算暫存空間。可用 `--model /path/to/local/Qwen3-8B` 指定本機模型。也可提供自己的文章與問題。

```bash
../../.venv/bin/python demo.py --context article.txt --question 'Who is the curator?' --limit 64
```

範例先建立文章 KV，再分別用完整與解壓後的 KV 回答同一問題。解壓使用全新的 `KVCompressor(None, None)`，且在 `decompress()` 執行期間攔截模型呼叫。此範例使用同一個 Python 程序。內建合成文章在本機的實測如下，另一台機器可能有數值差異。

```text
route=prose S=4634 raw=683311104 saved=11082713 ratio=61.66x
Full cache: Amelie Carson
Key Plus:   Amelie Carson
```

這一題只走短文路徑。官方的 252.05× 是整組題目的倍率，不能當成每篇文章都能達到的數值。

## 本機驗證

壓縮倍率用原始 KV 的總位元組除以 `torch.save` 序列化後的總位元組。Performance 用壓縮後總得分除以完整 KV 總得分再乘 100。依各題上限 greedy 生成，不分大小寫檢查答案字串。多答案題依本機題目設定計入命中比例。分子與分母都是逐題加總。

| 配對分組 | 題數 | Precision 倍率 | Key Plus 倍率 | Precision 得分 | Key Plus 得分 | 完整 KV 得分 |
|---|---:|---:|---:|---:|---:|---:|
| 全部 | 75 | 92.82× | 131.90× | 47.25 | 50.25 | 缺 8 題 |
| 有完整對照 | 67 | 84.48× | 120.81× | 39.75 | 42.75 | 47.60 |
| 前輪保留集 | 30 | 95.52× | 120.91× | 14.75 | 16.75 | 18.50 |
| 新增一般文章 | 13 | 55.81× | 100.01× | 3.00 | 4.00 | 8.00 |
| 所有短篇一般文章 | 14 | 53.25× | 63.37× | 5.00 | 5.00 | 5.00 |
| 所有長篇一般文章 | 21 | 56.02× | 112.48× | 12.00 | 15.00 | 16.00 |

- 各列有重疊。`paired.csv` 僅含匿名編號、分組、路徑、長度、各版位元組與本機得分。空白的 `full_credit` 代表缺少對照，不能補成零。`verify.py` 可重算表格，完整原始文章和問題不隨報告發布。
- 同一份 75 題資料中，Key Plus 比 Precision 多得分的題目是 C28、C29、C68、C69，少得分的是 C66。67 題完整對照的本機 Performance 為 89.81，Precision 為 83.51。實際官方成績的高低次序相反，顯示本機測試無法保證過線。
- 這批資料用於選參和回歸。短文採已測的 Key 設定，長文採已測的 TC200 設定，結構化內容採 Precision 設定。配對前核對分流、位置、預算及打包。共用先前同配置的逐題結果，沒有對 Key Plus 獨立跑 75 次完整推論。
- 另在 221 筆輸入核對分流。Key Plus 的正式程式直接重跑 2 篇短文及 1 篇長文。壓縮資料、解壓後 KV、遮罩和生成結果均與對應分支一致。額外打包在 66 份資料逐位元還原，另抽 12 份檢查完整 KV。
- RTX 5070 Ti 16 GB 部分權重卸載至 CPU。Key Plus 直接抽查 3 題最慢 32.98 秒，Key 重跑 31 篇最慢 45.72 秒。包括預填、壓縮、序列化、解壓及生成，排除載入模型和未壓縮對照。其他題目仍可能超過 60 秒。

## 交接時要留意的風險

1. 本版的正式分數只比門檻多 0.17。保留這兩個檔案的雜湊，實驗另開目錄。
2. 問題必須在解壓後從原長度 `S` 開始輸入。密集路徑不同 head 的有效長度不同，忽略 mask 會讓補零項參與 softmax。
3. 題型比例對倍率影響很大。稀疏欄位只留少量位置，長篇一般文章仍要保留大量向量。看總位元組和逐題損益，避免用少數高倍率樣本推算官方分數。
4. 規則檢查涵蓋檔案、匯入、hook、第一筆 KV、遮罩、有限值、解壓穩定性與禁止解壓呼叫模型。實際判定以主辦方為準。
