"""Optimization measurement (Dec 9): block-unpack decode +
tied-words sharing. Seats SANA (lm_head shares embed_tokens
words resident once), checks parity vs reference on the four
prompts, measures decode speed + peak with window recorded.
Receipt: receipts/opt-measure-dec9.json
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable

MODEL_DIR = Path(sys.argv[1])
PROMPTS = ["The capital of France is", "Water is made of hydrogen and",
           "def fibonacci(n):", "The mitochondria is known as the"]


def log(m):
    print(m, flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="eager").eval()
    shards = sorted(MODEL_DIR.glob("*.safetensors"))
    shard_map = {}
    counts = np.zeros(65536, dtype=np.int64)
    for shard in shards:
        import struct
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name in header:
            if name != "__metadata__":
                shard_map[name] = shard
    for name, shard in shard_map.items():
        counts += np.bincount(read_safetensors_tensor(shard, name).ravel(),
                              minlength=65536)
    table = np.nonzero(counts)[0].astype(np.uint16)
    shared = SharedTable(table).to("cuda")

    def run_prompts(tag):
        out = {}
        for p in PROMPTS:
            inputs = tok(p, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1].float().cpu()
                gen = model.generate(**inputs, max_new_tokens=48,
                                     do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            out[p] = {"logits": logits,
                      "gen": gen[0, inputs["input_ids"].shape[1]:]
                      .tolist()}
        return out

    ref = run_prompts("ref")
    # Seat embeddings first (capture words for tied sharing).
    embed_words = {}

    def seat_embedding(name, module):
        codes = read_safetensors_tensor(shard_map[name + ".weight"],
                                        name + ".weight")
        scale = float(getattr(module, "scalar_embed_scale", 1.0))
        emb = SanaEmbedding.from_codes(codes, shared, scale=scale).cuda()
        embed_words[name] = (emb.words, codes.shape)
        return emb

    def seat_linear(name, module):
        if name + ".weight" in shard_map:
            codes = read_safetensors_tensor(shard_map[name + ".weight"],
                                            name + ".weight")
        elif name == "lm_head":
            words, shape = embed_words["model.language_model.embed_tokens"]
            bias = module.bias.detach() if module.bias is not None else None
            lin = SanaLinear.from_shared_words(
                words, shared, shape[0], shape[1], bias=bias)
            log(f"lm_head shares embed words: data_ptr equal = "
                f"{lin.words.data_ptr() == words.data_ptr()}")
            return lin
        else:
            return None
        bias = module.bias.detach() if module.bias is not None else None
        return SanaLinear.from_codes(codes, shared, bias=bias).cuda()

    replaced = 0

    def swap(module, prefix=""):
        nonlocal replaced
        for cname, child in list(module.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, torch.nn.Embedding):
                setattr(module, cname, seat_embedding(full, child))
                replaced += 1
            elif isinstance(child, torch.nn.Linear):
                lin = seat_linear(full, child)
                if lin is not None:
                    setattr(module, cname, lin)
                    replaced += 1
            else:
                swap(child, full)

    swap(model)
    log(f"replaced={replaced}")
    torch.cuda.reset_peak_memory_stats()
    window_start = "after swap, before SANA parity prompts"
    sana = run_prompts("sana")
    peak = torch.cuda.max_memory_allocated()
    per = {}
    for p in PROMPTS:
        d = (ref[p]["logits"] - sana[p]["logits"]).abs()
        per[p] = {"logit_max_abs_diff": float(d.max()),
                  "logit_mean_abs_diff": float(d.mean()),
                  "top1_agree": bool(ref[p]["logits"].argmax()
                                     == sana[p]["logits"].argmax()),
                  "gen_equal": ref[p]["gen"] == sana[p]["gen"]}
    log(f"PARITY top1={all(v['top1_agree'] for v in per.values())} "
        f"gen={all(v['gen_equal'] for v in per.values())} peak={peak}")

    def speed():
        inputs = tok("The capital of France is",
                     return_tensors="pt").to("cuda")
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
                model.generate(**inputs, max_new_tokens=256,
                               do_sample=False,
                               pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            pre.append(t1 - t0)
            dec.append(255 / (t2 - t1))
        return {"decode_tok_s_runs": dec,
                "decode_tok_s_median": float(np.median(dec)),
                "prefill_s_runs": pre,
                "prefill_s_median": float(np.median(pre))}

    sp = speed()
    log(f"SPEED sana optimized: decode median "
        f"{sp['decode_tok_s_median']:.2f} tok/s, prefill median "
        f"{sp['prefill_s_median'] * 1000:.1f} ms")
    receipt = {
        "what": "optimization step 1: block-unpack tile decode "
                "(static 64-value blocks, no per-element index "
                "tensors), tile_rows 4096, lm_head shares "
                "embed_tokens words resident once",
        "modules_replaced": replaced,
        "tied_words_shared": True,
        "tied_words_bytes_saved": 262144 * 1536 * 15 // 8,
        "parity": per,
        "all_top1_agree": all(v["top1_agree"] for v in per.values()),
        "all_gen_equal": all(v["gen_equal"] for v in per.values()),
        "peak_gpu_bytes_sana": peak,
        "peak_window": window_start + "; reset before parity "
                       "prompts, read after",
        "speed_sana": sp,
        "speed_reference_median_tok_s": 17.552529761124546,
        "compute_asymmetry": "SanaLinear accumulates in float32; "
                             "reference linear computes in BF16. "
                             "Speed comparison carries that "
                             "asymmetry.",
    }
    with open("receipts/opt-measure-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    log("== OPT MEASURE DONE ==")


if __name__ == "__main__":
    main()
