"""Hybrid lazy-cache measurement (Darren ruling Dec 9):
boot pre-derives hot tensors (embeddings, lm_head, layers
0-3), remaining sections resolve on first use and cache,
states released after resolve. Measures boot time,
first-token latency, steady tok/s, peak + steady resident,
parity vs A. Receipt: receipts/hybrid-measure-dec9.json
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.hybrid_layer import HybridEmbedding, HybridLinear
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable

MODEL_DIR = Path(sys.argv[1])
PROMPTS = ["The capital of France is", "Water is made of hydrogen and",
           "def fibonacci(n):", "The mitochondria is known as the"]
HOT_LAYERS = 4


def log(m):
    print(m, flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    t_load = time.perf_counter() - t0

    def run_prompts():
        out = {}
        for p in PROMPTS:
            inputs = tok(p, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1].float().cpu()
                gen = model.generate(**inputs, max_new_tokens=48,
                                     do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            out[p] = {"logits": logits,
                      "gen": gen[0, inputs["input_ids"].shape[1]:].tolist()}
        return out

    def speed():
        inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=64, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        dec, pre = [], []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(**inputs)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=256, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            pre.append(t1 - t0)
            dec.append(255 / (t2 - t1))
        return {"decode_tok_s_median": float(np.median(dec)),
                "prefill_s_median": float(np.median(pre))}

    a = run_prompts()
    a_speed = speed()
    log(f"A speed {a_speed['decode_tok_s_median']:.2f}")

    shard_map = {}
    counts = np.zeros(65536, dtype=np.int64)
    for shard in sorted(MODEL_DIR.glob("*.safetensors")):
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name in header:
            if name != "__metadata__":
                shard_map[name] = shard
    for name, shard in shard_map.items():
        counts += np.bincount(read_safetensors_tensor(shard, name).ravel(),
                              minlength=65536)
    shared = SharedTable(np.nonzero(counts)[0].astype(np.uint16)).to("cuda")
    embed_words = {}
    hybrid_mods = {}

    torch.cuda.synchronize()
    t_boot0 = time.perf_counter()

    def swap(module, prefix=""):
        for cname, child in list(module.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, torch.nn.Embedding):
                codes = read_safetensors_tensor(shard_map[full + ".weight"],
                                                full + ".weight")
                scale = float(getattr(child, "scalar_embed_scale", 1.0))
                emb = SanaEmbedding.from_codes(codes, shared,
                                               scale=scale).cuda()
                embed_words[full] = (emb.words, codes.shape)
                setattr(module, cname, HybridEmbedding(emb, shared))
            elif isinstance(child, torch.nn.Linear):
                bias = child.bias.detach() if child.bias is not None else None
                if full + ".weight" in shard_map:
                    codes = read_safetensors_tensor(
                        shard_map[full + ".weight"], full + ".weight")
                    sana = SanaLinear.from_codes(codes, shared,
                                                 bias=bias).cuda()
                elif full == "lm_head":
                    words, shape = embed_words[
                        "model.language_model.embed_tokens"]
                    sana = SanaLinear.from_shared_words(
                        words, shared, shape[0], shape[1], bias=bias)
                else:
                    continue
                hy = HybridLinear(sana)
                hybrid_mods[full] = hy
                setattr(module, cname, hy)
            else:
                swap(child, full)

    swap(model)
    # Pre-derive hot sections: lm_head + layers 0..HOT_LAYERS-1.
    hot = 0
    for name, hy in hybrid_mods.items():
        parts = name.split(".")
        layer_idx = None
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                layer_idx = int(parts[i + 1])
        if name == "lm_head" or (layer_idx is not None
                                 and layer_idx < HOT_LAYERS):
            hy.resolve()
            hot += 1
    torch.cuda.synchronize()
    boot_s = time.perf_counter() - t_boot0
    log(f"hybrid boot: {boot_s:.2f}s, hot pre-derived {hot}, "
        f"lazy {len(hybrid_mods) - hot}")

    torch.cuda.reset_peak_memory_stats()
    # First-token latency: fresh generate, first token includes
    # lazy resolves of remaining sections.
    inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    tf0 = time.perf_counter()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=1, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    first_token_s = time.perf_counter() - tf0
    resolved_after_first = sum(1 for h in hybrid_mods.values() if h.resolved)
    log(f"first token {first_token_s:.2f}s, resolved "
        f"{resolved_after_first}/{len(hybrid_mods)}")

    h = run_prompts()
    peak = torch.cuda.max_memory_allocated()
    steady = torch.cuda.memory_allocated()
    per = {}
    for p in PROMPTS:
        d = (a[p]["logits"] - h[p]["logits"]).abs()
        per[p] = {"logit_max_abs_diff": float(d.max()),
                  "logit_mean_abs_diff": float(d.mean()),
                  "top1_agree": bool(a[p]["logits"].argmax()
                                     == h[p]["logits"].argmax()),
                  "gen_equal": a[p]["gen"] == h[p]["gen"]}
    sp = speed()
    steady_after_speed = torch.cuda.memory_allocated()
    log(f"HYBRID parity top1={all(v['top1_agree'] for v in per.values())} "
        f"gen={all(v['gen_equal'] for v in per.values())} "
        f"speed {sp['decode_tok_s_median']:.2f} peak {peak} "
        f"steady {steady_after_speed}")
    receipt = {
        "what": "hybrid lazy-cache shipping mode: hot sections "
                "(embeddings, lm_head, layers 0-3) pre-derived "
                "at boot; remaining sections resolve on first "
                "use, cache derived BF16 weights, release "
                "packed states after resolve",
        "boot_s": boot_s,
        "model_load_s": t_load,
        "hot_pre_derived": hot,
        "lazy_sections": len(hybrid_mods) - hot,
        "first_token_latency_s": first_token_s,
        "resolved_after_first_token": resolved_after_first,
        "speed": sp,
        "matched_A_speed": a_speed,
        "speed_ratio_vs_matched_A": sp["decode_tok_s_median"] / a_speed["decode_tok_s_median"],
        "peak_gpu_bytes": peak,
        "steady_resident_bytes": steady_after_speed,
        "peak_window": "reset at boot end, before first token, read after parity prompts",
        "vs_A": per,
        "axes": {
            "stored_size": "SANA states 9,605,993,972 B canonical; "
                           "unchanged by execution mode",
            "resident_memory": "converges to resolved sections "
                               "in use; states released per "
                               "section after resolve",
        },
    }
    with open("receipts/hybrid-measure-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    log("== HYBRID DONE ==")


if __name__ == "__main__":
    main()
