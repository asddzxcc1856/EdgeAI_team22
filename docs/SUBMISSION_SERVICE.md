# 組員上傳測試服務

組員把 `compress.py`（必填）與 `assets.pt`（選填，≤100 MiB）上傳到主機，主機的 worker 會用統一協定評估並更新排行榜。
結果均為**本地**成績（真實 Qwen3-8B KV、本地評分規則），**不是**官方排行榜。

## 主機端（你）
```bash
python -m framework.submission.manage_tokens add alice      # 為每位組員產生 token，印出一次
python -m framework.submission.server --port 8765            # 上傳 + 排行榜網頁 http://<主機IP>:8765/
python -m framework.submission.worker --max-gpu-gib 8        # 另開終端機，逐一處理佇列（單 GPU 序列執行）
```
`worker --once` 可處理完佇列即結束。tokens 存在 `submissions/tokens.json`（已 gitignore，權限 600）。

## 組員端（只需 Python 標準庫）
```bash
python -m framework.submission.client --server http://<主機IP>:8765 --token <TOKEN> \
    --name my_method --compress ./compress.py [--assets ./assets.pt]
python -m framework.submission.client --server http://<主機IP>:8765 --status <id>
```
上傳後回傳 `id`，狀態：`queued → running → done / failed`。`failed` 的原因在 `note`，日誌在主機的
`submissions/inbox/<id>/{smoke,real}.log`。

## 評估流程（每份上傳）
1. **靜態檢查**（`framework/submission/policy.py`）：只允許白名單 import（`torch, math, numpy …`）、禁止
   `os/subprocess/socket/open/exec/eval`、必須有 `KVCompressor.__init__(model, tokenizer) / compress(kv, queries, info) / decompress(compressed)`。
   白名單請依比賽實際允許的套件修改 `ALLOWED_IMPORTS`。
2. **合成資料 smoke test**：介面、shape/dtype、**獨立 process** decompress。
3. **真實 Qwen3-8B KV 基準**（calibration 集）：實際 `torch.save` 位元組、獨立 process 還原、貪婪生成、與未壓縮 baseline 比分。
4. 依官方規則排名：Performance ≥ 95 才合格，合格者依 CR（兩位小數）排序，同分比 Performance。

## 安全與營運注意
- **靜態檢查只是 lint，不是沙箱**：上傳的程式會在主機上以你的帳號執行。只發 token 給信任的組員；token 不要進 git。
- 伺服器預設監聽 `0.0.0.0`、無 HTTPS；僅限內網/VPN 使用，或改 `--host 127.0.0.1` 搭配 SSH tunnel。
- 每個階段有逾時（smoke 15 分、real 60 分）。
- worker 載入 Qwen3-8B 需要 GPU 記憶體；若 GPU 被其他工作占用，調低 `--max-gpu-gib`，且避免與其他評估同時跑。
- 每次上傳都產生新 id，不會覆寫舊結果。
- `assets.pt` 會和 `compress.py` 放在同一目錄；方法需自行以 `__file__` 同目錄路徑載入（比賽實際載入方式確認後再調整）。
