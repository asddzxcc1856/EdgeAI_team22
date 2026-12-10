# leaderboard/

每個 `local_<method>.json` 是一個方法在**共同 benchmark**上的本地結果（由 `scripts/test_method.sh` 產生）。
把自己的 json `git add` 後 push，大家執行 `scripts/compare_results.sh` 就能看到合併排名。
只有 `bench` 欄位相同的結果可以互相比較；結果為本地成績，非官方。
