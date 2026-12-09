"""A/B/C matched operator arms (Dec 9, GePeTto 8:34).

A: dense BF16 reference path (checkpoint model as-is).
B: native SANA FP32 current (block unpack, f32 accumulation).
C: native SANA reference-equivalent BF16 path (same seating,
   BF16 tile decode + BF16 matmul).
Matched inputs/shapes/hardware; per-arm latency (decode tok/s,
prefill) + numerical differences vs A on the four prompts.
Receipt: receipts/abc-arms-dec9.json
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
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()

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
                "prefill_s_median": float(np.median(pre)),
                "decode_runs": dec, "prefill_runs": pre}

    arms = {}
    torch.cuda.reset_peak_memory_stats()
    a = run_prompts()
    arms["A_dense_bf16"] = {"speed": speed(),
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
    log(f"A speed {arms['A_dense_bf16']['speed']['decode_tok_s_median']:.2f}")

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
                setattr(module, cname, emb)
            elif isinstance(child, torch.nn.Linear):
                bias = child.bias.detach() if child.bias is not None else None
                if full + ".weight" in shard_map:
                    codes = read_safetensors_tensor(
                        shard_map[full + ".weight"], full + ".weight")
                    setattr(module, cname, SanaLinear.from_codes(
                        codes, shared, bias=bias).cuda())
                elif full == "lm_head":
                    words, shape = embed_words[
                        "model.language_model.embed_tokens"]
                    setattr(module, cname, SanaLinear.from_shared_words(
                        words, shared, shape[0], shape[1], bias=bias))
            else:
                swap(child, full)

    swap(model)

    def diffs(tag, res):
        per = {}
        for p in PROMPTS:
            d = (a[p]["logits"] - res[p]["logits"]).abs()
            per[p] = {"logit_max_abs_diff": float(d.max()),
                      "logit_mean_abs_diff": float(d.mean()),
                      "top1_agree": bool(a[p]["logits"].argmax()
                                         == res[p]["logits"].argmax()),
                      "gen_equal": a[p]["gen"] == res[p]["gen"]}
        log(f"{tag} top1={all(v['top1_agree'] for v in per.values())} "
            f"gen={all(v['gen_equal'] for v in per.values())}")
        return per

    SanaLinear.compute_bf16 = False
    torch.cuda.reset_peak_memory_stats()
    b = run_prompts()
    arms["B_sana_fp32"] = {"speed": speed(),
                           "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                           "vs_A": diffs("B", b)}
    log(f"B speed {arms['B_sana_fp32']['speed']['decode_tok_s_median']:.2f}")

    SanaLinear.compute_bf16 = True
    torch.cuda.reset_peak_memory_stats()
    c = run_prompts()
    arms["C_sana_bf16"] = {"speed": speed(),
                           "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                           "vs_A": diffs("C", c)}
    log(f"C speed {arms['C_sana_bf16']['speed']['decode_tok_s_median']:.2f}")

    receipt = {
        "what": "matched operator arms A/B/C: same model, prompts, "
                "hardware (A100 SXM4 80GB), 256-token greedy speed "
                "protocol; B and C share one seating",
        "arms": arms,
        "profile_basis": "decode+lookup 76.5% of wall (synchronized "
                         "upper bound); unpack elementwise ops top "
                         "CUDA consumers (profile-decode-dec9.json)",
        "interpretation_rule": "if C closes the gap with parity, "
                               "recoverable implementation cost is "
                               "identified; fused state-resolution "
                               "matmul remains the intrinsic-cost "
                               "experiment",
    }
    with open("receipts/abc-arms-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    log("== ABC DONE ==")


if __name__ == "__main__":
    main()
