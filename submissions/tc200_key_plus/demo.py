"""One local Qwen3-8B KV round trip, with a question appended after decompression."""
import argparse
import io
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from verify import HERE, CODE, verify_file, asset


def sample():
    # A new example for exercising the API. No evaluation data is required.
    rng = random.Random(20261213)
    colors = "amber bronze violet white yellow ivory blue plum sage copper".split()
    trees = "birch oak elm pine maple spruce larch aspen rowan willow".split()
    objects = "vase cup book frame desk lamp clock notebook mirror basket".split()
    rows = ["The museum staff kept these notes about the rooms they visited."]
    for i in range(230):
        c, t, o = (rng.choice(words) for words in (colors, trees, objects))
        rows.append(f"In room {i+1} the {c} {o} stood near a {t} carving with {rng.randint(4,89)} leaves.")
    rows.insert(116, "The museum curator is named Amelie Carson.")
    return "\n".join(rows), "What is the full name of the museum curator? Give just the name."


def split(tok, context, question):
    message = [{"role": "user", "content": context + "\n\n" + question}]
    text = tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cut = text.index(context) + len(context)
    return [tok(part, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            for part in (text[:cut], text[cut:])]


def greedy(model, tok, cache, question, S, limit):
    """Apply each compressed head's mask. New positions start at S, even for a shorter cache."""
    cfg, body = model.config, model.model
    H, G, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    stop = model.generation_config.eos_token_id
    eos = set(stop if isinstance(stop, (tuple, list)) else [stop])
    eos.add(tok.eos_token_id)
    past = [None] * len(cache)
    answer = []
    device = question.device
    tokens = question
    n = 0
    for _ in range(limit):
        T = tokens.shape[1]
        x = body.embed_tokens(tokens)
        pos = torch.arange(S + n, S + n + T, device=device)[None]
        cos, sin = body.rotary_emb(x, pos)
        causal = torch.ones(T, T+n, dtype=torch.bool, device=device).tril(diagonal=n)
        for i, layer in enumerate(body.layers):
            ck, cv, *extra = cache[i]
            visible = extra[0] if extra else torch.ones(ck.shape[:3], device=device, dtype=torch.bool)
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(1, T, H, D)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(1, T, G, D)).transpose(1, 2)
            v = a.v_proj(h).view(1, T, G, D).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past[i] is not None:
                k = torch.cat((past[i][0], k), dim=2)
                v = torch.cat((past[i][1], v), dim=2)
            past[i] = k, v
            mask = torch.cat((visible.unsqueeze(2).expand(-1, -1, T, -1),
                              causal[None, None].expand(1, G, T, -1)), dim=3)
            K = torch.cat((ck, k), dim=2).repeat_interleave(H // G, dim=1)
            V = torch.cat((cv, v), dim=2).repeat_interleave(H // G, dim=1)
            out = F.scaled_dot_product_attention(q, K, V, attn_mask=mask.repeat_interleave(H // G, dim=1),
                                                 scale=a.scaling)
            x = x + a.o_proj(out.transpose(1, 2).reshape(1, T, H*D))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        tokens = model.lm_head(body.norm(x[:, -1:])).argmax(dim=-1)
        answer.append(tokens.item())
        if answer[-1] in eos:
            break
        n += T
    return tok.decode(answer, skip_special_tokens=True)


@torch.inference_mode()
def main(args):
    verify_file(HERE / "compress.py", 58_556, CODE)
    asset()
    from compress import KVCompressor
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device with bf16 support is required for this example")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    context, question = sample()
    if args.context:
        context = args.context.read_text(encoding="utf-8").strip()
        question = args.question
    if not context or not question:
        raise ValueError("Both context and question must be nonempty")
    ids, followup = split(tok, context, question)
    S = ids.shape[1]
    if not 64 <= S <= 16384:
        raise ValueError(f"Demo expects 64 to 16384 context tokens, got {S}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        device_map="auto", max_memory={0: f"{args.gpu_gib}GiB", "cpu": "60GiB"}).eval()
    if len(model.model.layers) != 36 or model.config.num_key_value_heads != 8 or model.config.head_dim != 128:
        raise ValueError("Use Qwen/Qwen3-8B with its original tokenizer and RoPE configuration")
    encoder = KVCompressor(model, tok)
    full = model.model(input_ids=ids, use_cache=True).past_key_values
    kv = [(layer.keys, layer.values) for layer in full.layers]
    reference = greedy(model, tok, kv, followup, S, args.limit)
    raw = sum(t.numel()*t.element_size() for pair in kv for t in pair)
    info = dict(input_ids=ids, context_length=S, query_window=encoder.query_window)
    # This submission builds its own probes and does not consume the queries argument.
    obj = encoder.compress(kv, None, info)
    route = encoder.last_stats["route"]
    stream = io.BytesIO()
    torch.save(obj, stream)
    size = stream.tell()
    stream.seek(0)
    del obj, encoder, full, kv
    decoder = KVCompressor(None, None)
    payload = torch.load(stream, weights_only=True, map_location="cuda")

    def forbid_forward(*_):
        raise RuntimeError("A model was called during decompress")

    hook = torch.nn.modules.module.register_module_forward_pre_hook(forbid_forward)
    try:
        restored = decoder.decompress(payload)
    finally:
        hook.remove()
    if len(restored) != 36:
        raise ValueError("Wrong number of layers")
    for k, v, *mask in restored:
        L = k.shape[2]
        if not (k.shape == v.shape == (1, 8, L, 128) and 0 < L <= S and k.dtype == v.dtype == torch.bfloat16):
            raise ValueError("Unexpected shape or dtype")
        if mask and (mask[0].shape != (1,8,L) or mask[0].dtype != torch.bool):
            raise ValueError("Unexpected mask")
        if not (torch.isfinite(k).all() and torch.isfinite(v).all()):
            raise ValueError("Non-finite KV")
    result = greedy(model, tok, restored, followup, S, args.limit)
    print(f"route={route} S={S} raw={raw} saved={size} ratio={raw/size:.2f}x")
    print("Full cache:", reference)
    print("Key Plus:  ", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="cached model or local snapshot")
    parser.add_argument("--gpu-gib", type=int, default=10, help="GPU weight budget on a single GPU")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--context", type=Path, help="optional local UTF-8 text")
    parser.add_argument("--question")
    args = parser.parse_args()
    if bool(args.context) != bool(args.question) or args.limit < 1:
        parser.error("Use --context and --question together and specify a positive --limit")
    main(args)
