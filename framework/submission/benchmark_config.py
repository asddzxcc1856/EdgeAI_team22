"""The ONE benchmark that uploads and host results are ranked on (same questions, same scoring).
Change here -> new bench key -> the leaderboard starts a new, separate ranking (old ones stay visible)."""
CURRENT = dict(source="ruler", lengths=[4096], per_task=1, seed=0, cap_new_tokens=64)


def bench_key(c=None) -> str:
    c = c or CURRENT
    return f"{c['source']}-L{'+'.join(map(str, c['lengths']))}-p{c['per_task']}-s{c['seed']}-c{c['cap_new_tokens']}"


def runner_args(c=None) -> list:
    c = c or CURRENT
    return ["--source", c["source"], "--lengths", *map(str, c["lengths"]), "--per-task", str(c["per_task"]),
            "--seed", str(c["seed"]), "--cap-new-tokens", str(c["cap_new_tokens"])]
