# 公開上傳測試服務（免帳號、免密碼）

任何人打開網頁、選好 `compress.py`（必填）與 `assets.pt`（選填，≤100 MiB）按上傳，主機的 worker 就會用統一協定評估並更新排行榜。
結果均為**本地**成績（真實 Qwen3-8B KV、本地評分規則），**不是**官方排行榜。

## 主機端
```bash
python -m framework.submission.server --port 8765     # 網頁 http://<主機IP>:8765/ ：上傳表單 + 排行榜 + 最近上傳狀態
python -m framework.submission.worker --max-gpu-gib 8 # 另開終端機：逐一處理佇列（單 GPU 序列執行）
```
`worker --once` 處理完佇列即結束。若 bwrap 不存在，worker 會**拒絕執行**上傳的程式（fail-safe）。

## 使用者端
- 瀏覽器：開網頁 → 填方法名稱 → 選檔 → Upload，頁面會自動輪詢狀態（`queued → running → done / failed`）。
- 命令列（只需標準庫）：
  `python -m framework.submission.client --server http://<主機IP>:8765 --author 你的名字 --name my_method --compress compress.py [--assets assets.pt]`

## 因為沒有帳號，安全靠這幾層（上傳的是「會被執行的程式」）
1. **靜態 lint**（`policy.py`）：import 白名單（`torch, math, numpy …`）、禁 `os/subprocess/socket/open/exec/eval`、必須有正確的 `KVCompressor` 介面。**這只是第一道，不是安全邊界。**
2. **bubblewrap 沙箱**（`framework/benchmark/sandbox.py`，**真正的隔離**）：上傳程式的 `compress` 與 `decompress` 各在獨立沙箱 process 內執行：
   無網路、獨立 pid/ipc/uts/user namespace、唯讀系統與 `framework/`、**看不到家目錄、資料集、實驗結果、SSH 金鑰、GPU 與模型**，
   只有一個臨時工作目錄可寫；另有 CPU 時間與單檔大小 rlimit。`tests/test_sandbox.py` 以刻意惡意的程式驗證上述各項都被擋下。
3. **濫用控制**：每個 IP 每小時 6 次、佇列上限 30、上傳 ≤130 MB、每階段逾時（smoke 15 分、real 60 分）。
4. 每次上傳都有新 id，不覆寫舊結果；信任的主程序（含載入模型的程序）**從不**執行上傳的程式碼。

## 仍然存在的風險 / 限制
- 沙箱不是對抗核心層漏洞的硬邊界；不要把埠直接暴露到公網，建議內網 / VPN，或放在帶 HTTPS 與額外限流的反向代理之後。
- 沙箱內只用 **CPU**（為了不讓程式碰到 GPU / 模型），上傳方法若依賴 GPU 在此不會被正確評估；比賽若在 GPU 上跑，結果速度會與官方不同。
- 排行榜用的是「自填暱稱」，無法防止冒名；同名/洗版只受速率限制。
- 靜態白名單請依比賽實際允許的套件修改 `policy.ALLOWED_IMPORTS`。
- `assets.pt` 與 `compress.py` 放在同一目錄；方法需以 `__file__` 同目錄路徑載入（比賽實際載入方式確認後再調整）。
- worker 載入 Qwen3-8B 需要 GPU 記憶體，請勿與其他評估同時跑，必要時調低 `--max-gpu-gib`。

## 你自己的結果也放上排行榜（與上傳者同榜排名）
所有人（含你）必須在**同一個 benchmark** 上排名才公平。目前的 benchmark 定義在 `framework/submission/benchmark_config.py`
（預設 RULER、4096、每任務 1 題、seed 0）；worker 對每份上傳都用這組設定跑。

```bash
# 你自己的方法用「同一組設定」跑完後，發布到排行榜：
scripts/publish_results.sh --member host --glob 'experiments/results/*ruler4k-*'
```
- 只有 bench 與目前設定相同的紀錄會一起排名；其他 benchmark 的紀錄放在網頁下方「NOT comparable」折疊區。
- 重複發布同一個實驗目錄只會取代舊紀錄。改 `benchmark_config.CURRENT` 會開啟新的排名，舊的仍保留可看。
- 注意：上傳者在沙箱內跑（時間欄含 process 啟動與檔案搬移），你的本機結果不在沙箱內；**CR 與 Performance 可比，延遲欄不完全可比**。
