"""Run the teammates' benchmark (framework.benchmark.real_runner from origin/main, checked out at ../team_main)
inside a worker job, reusing the worker's loaded model.

queue: --method script:tools/run_team_bench.py --script-args "<real_runner args...>" --out /dev/null
"""
import os
import sys

TEAM = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "team_main"))
argv = globals().get("JOB_ARGV", sys.argv)
cwd = os.getcwd()
sys.path.insert(0, TEAM)
os.chdir(TEAM)
_model, _tok = globals().get("model"), globals().get("tok")
old_impl = _model.config._attn_implementation if _model is not None else None
try:
    import importlib
    importlib.invalidate_caches()
    # a previous job's "kvmask" attention points at the previous (deleted) kv_loader module: drop it
    from transformers import AttentionInterface, AttentionMaskInterface
    AttentionInterface._global_mapping.pop("kvmask", None)
    AttentionMaskInterface._global_mapping.pop("kvmask", None)
    from framework.data_loader import kv_loader
    # the official grader's info carries input_ids / context_length / query_window; this harness omits them
    _orig_collect = kv_loader.collect_kv

    def _collect(model_, input_ids, query_len=64):
        d = _orig_collect(model_, input_ids, query_len)
        d["info"].update(input_ids=input_ids[:, :-1].clone(), context_length=d["info"]["seq_len"],
                         query_window=query_len)
        return d
    kv_loader.collect_kv = _collect
    from framework.benchmark import real_runner
    if _model is not None:
        kv_loader.load_model = lambda *a, **k: (_model, _tok)
        real_runner.kv_loader.load_model = kv_loader.load_model
    real_runner.kv_loader.collect_kv = _collect
    sys.argv = ["real_runner"] + argv[1:]
    real_runner.main()
finally:
    os.chdir(cwd)
    if _model is not None and old_impl:
        _model.set_attn_implementation(old_impl)
    sys.path.remove(TEAM)
    for m in [m for m in sys.modules if m.startswith("framework") or m.startswith("methods.")]:
        del sys.modules[m]
