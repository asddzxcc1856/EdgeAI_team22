"""Build a generic calibration corpus (model-generated prose + synthetic haystacks, no benchmark data) and collect
per-(layer, kv-head) second-moment statistics of pre-RoPE K, V and Q for transform coding.

usage: python tools/calib_collect.py OUT_DIR [n_docs]
writes OUT_DIR/texts.json, OUT_DIR/stats.pt
"""
import json
import os
import random
import string
import sys
import time
import uuid

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import kvbench  # noqa: E402

argv = globals().get("JOB_ARGV", sys.argv)
out = argv[1]
n_gen = int(argv[2]) if len(argv) > 2 else 96
os.makedirs(out, exist_ok=True)
if "model" not in globals():
    model, tok = kvbench.load_model(os.environ.get("QWEN_PATH", f"{kvbench.ROOT}/models/Qwen3-8B"))
L, H, HD = 36, 8, 128
rng = random.Random(0)

TOPICS = ["the history of the printing press", "photosynthesis", "a small fishing village", "the stock market crash",
          "medieval castles", "quantum computing", "the life of a fictional painter", "volcanoes", "jazz music",
          "a detective investigating a theft", "ancient Rome", "machine learning", "the Amazon rainforest",
          "a football championship", "the invention of the telephone", "coral reefs", "a space mission to Mars",
          "the French revolution", "a family reunion", "nuclear energy", "the human immune system", "chess strategy",
          "a fictional company merger", "climate change policy", "the Silk Road", "a mountain expedition",
          "the economics of coffee", "a court case about a patent", "the architecture of cathedrals", "bird migration",
          "a university research lab", "the history of mathematics"]
STYLES = ["Write a long, detailed encyclopedia article about {}.", "Write a long short story about {}.",
          "Write a long news report with many names, dates and numbers about {}.",
          "Write a long technical report with sections and lists about {}.",
          "Write a long dialogue-rich narrative involving {}.", "Write a long Q&A style FAQ about {}."]

tf = f"{out}/texts.json"
if os.path.exists(tf):
    texts = json.load(open(tf))
else:
    prompts = [rng.choice(STYLES).format(rng.choice(TOPICS)) for _ in range(n_gen)]
    texts = []
    tok.padding_side = "left"
    t0 = time.time()
    BS = 48 if torch.cuda.get_device_properties(0).total_memory > 60e9 else 12
    for b in range(0, n_gen, BS):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for p in prompts[b:b + BS]]
        enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=1800, do_sample=True, temperature=0.9, top_p=0.95)
        texts += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"gen {len(texts)} {time.time() - t0:.0f}s", flush=True)
    json.dump(texts, open(tf, "w"))


def haystack(n_tok_target):
    """synthetic needle-in-a-haystack style context: filler prose from generated texts + key/value needles"""
    parts, n = [], 0
    while n < n_tok_target:
        r = rng.random()
        if r < 0.15:
            k = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(5, 12)))
            v = rng.choice([str(rng.randint(10 ** 6, 10 ** 7)), str(uuid.UUID(int=rng.getrandbits(128)))])
            s = f"One of the special magic {rng.choice(['numbers', 'uuids', 'keys'])} for {k} is: {v}. "
        elif r < 0.22:
            s = " ".join(f"{rng.choice(string.ascii_uppercase)}{rng.randint(1, 999)}" for _ in range(30)) + ". "
        else:
            s = rng.choice(texts)
            i = rng.randint(0, max(0, len(s) - 2000))
            s = s[i:i + 2000] + "\n\n"
        parts.append(s)
        n += len(s) // 4
    return "".join(parts)


ctxs = []
for i in range(24):
    tgt = rng.choice([4000, 8000, 12000, 15000])
    if i % 2 == 0:
        ctxs.append(haystack(tgt))
    else:
        s, n = [], 0
        while n < tgt:
            t = rng.choice(texts)
            s.append(t)
            n += len(t) // 4
        ctxs.append("\n\n".join(s))

# ---- statistics ----
SK = torch.zeros(L, H, HD, dtype=torch.float64, device="cuda")
SKK = torch.zeros(L, H, HD, HD, dtype=torch.float64, device="cuda")
SV = torch.zeros_like(SK)
SVV = torch.zeros_like(SKK)
SQ2 = torch.zeros(L, H, HD, dtype=torch.float64, device="cuda")   # sum of q^2 over grouped q-heads, pre-RoPE
SQQ = torch.zeros(L, H, HD, HD, dtype=torch.float64, device="cuda")
cnt = [0]
cur = {}


def mk_hooks(li):
    attn = model.model.layers[li].self_attn

    def hk(mod, inp, outp):  # [1,S,8,128]
        x = outp[0, 4:].double().transpose(0, 1)  # [8,S,128]
        SK[li] += x.sum(1)
        SKK[li] += x.transpose(1, 2) @ x

    def hv(mod, inp, outp):  # [1,S,1024]
        x = outp[0, 4:].double().view(-1, H, HD).transpose(0, 1)
        SV[li] += x.sum(1)
        SVV[li] += x.transpose(1, 2) @ x

    def hq(mod, inp, outp):  # [1,S,32,128]
        x = outp[0, 4:].double().view(-1, H, 4, HD).permute(1, 2, 0, 3).reshape(H, -1, HD)
        SQ2[li] += x.pow(2).sum(1)
        SQQ[li] += x.transpose(1, 2) @ x

    return [attn.k_norm.register_forward_hook(hk), attn.v_proj.register_forward_hook(hv),
            attn.q_norm.register_forward_hook(hq)]


hooks = [h for li in range(L) for h in mk_hooks(li)]
ntok = 0
try:
    for c in ctxs:
        ids = tok.apply_chat_template([{"role": "user", "content": c}], tokenize=True, add_generation_prompt=False,
                                      enable_thinking=False, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids[:, :16000].cuda()
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
        ntok += ids.shape[1] - 4
        print("ctx", ids.shape[1], flush=True)
finally:
    for h in hooks:
        h.remove()
Wo = model.model.layers[0].self_attn.o_proj.weight
WTW = torch.stack([
    torch.stack([sum((lambda w: w.T @ w)(model.model.layers[li].self_attn.o_proj.weight[:, (h * 4 + g) * HD:(h * 4 + g + 1) * HD].double())
                     for g in range(4)) for h in range(H)]) for li in range(L)])
torch.save(dict(n=ntok, SK=SK.cpu(), SKK=SKK.cpu(), SV=SV.cpu(), SVV=SVV.cpu(), SQ2=SQ2.cpu(), SQQ=SQQ.cpu(),
                WTW=WTW.cpu()), f"{out}/stats.pt")
print("done tokens", ntok)
