"""Boot-preload mode (Darren ruling Dec 9, 9:15 AM EST):
resolve every weight from the shared table once at load into
resident BF16 tensors; measure boot/load time, tok/s (same
protocol), peak memory, parity vs A on 4 prompts. Stored size
unchanged; resident memory is dense-sized, separate axes.
Receipt: receipts/preload-measure-dec9.json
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
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    t_load1 = time.perf_counter()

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

    # Boot-preload: seat SANA modules, then resolve each weight
    # once into a resident BF16 tensor and swap back to plain
    # nn.Linear / scaled embedding form with resolved weights.
    torch.cuda.synchronize()
    t_boot0 = time.perf_counter()
    resolved = {}

    def resolve_weight(name):
        codes = read_safetensors_tensor(shard_map[name], name)
        lin = SanaLinear.from_codes(codes.reshape(codes.shape[0], -1)
                                    if codes.ndim >= 2 else codes.reshape(1, -1),
                                    shared).cuda()
        w = torch.cat([lin._tile_weight(r0, min(r0 + 4096, lin.rows))
                       for r0 in range(0, lin.rows, 4096)])
        return w.to(torch.bfloat16).reshape(codes.shape)

    def swap(module, prefix=""):
        for cname, child in list(module.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, torch.nn.Embedding):
                w = resolve_weight(full + ".weight")
                with torch.no_grad():
                    child.weight.copy_(w)
                resolved[full] = w
            elif isinstance(child, torch.nn.Linear):
                if full + ".weight" in shard_map:
                    w = resolve_weight(full + ".weight")
                    with torch.no_grad():
                        child.weight.copy_(w)
                    resolved[full] = w
                elif full == "lm_head":
                    resolved[full] = "tied: shares embed_tokens weight"
            else:
                swap(child, full)

    swap(model)
    n_resolved = len(resolved)
    del resolved  # release second copies before peak window
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t_boot1 = time.perf_counter()
    boot_s = t_boot1 - t_boot0
    log(f"preload boot resolve: {boot_s:.2f}s for {n_resolved} modules")

    torch.cuda.reset_peak_memory_stats()
    p = run_prompts()
    peak = torch.cuda.max_memory_allocated()
    per = {}
    for pr in PROMPTS:
        d = (a[pr]["logits"] - p[pr]["logits"]).abs()
        per[pr] = {"logit_max_abs_diff": float(d.max()),
                   "logit_mean_abs_diff": float(d.mean()),
                   "top1_agree": bool(a[pr]["logits"].argmax()
                                      == p[pr]["logits"].argmax()),
                   "gen_equal": a[pr]["gen"] == p[pr]["gen"]}
    sp = speed()
    log(f"PRELOAD parity top1={all(v['top1_agree'] for v in per.values())} "
        f"gen={all(v['gen_equal'] for v in per.values())} "
        f"speed {sp['decode_tok_s_median']:.2f} peak {peak}")
    receipt = {
        "what": "boot-preload mode: weights resolved from shared "
                "table once at load into resident BF16 tensors",
        "boot_resolve_s": boot_s,
        "model_load_s": t_load1 - t_load0,
        "modules_resolved": n_resolved,
        "speed": sp,
        "matched_A_speed": a_speed,
        "speed_ratio_vs_matched_A": sp["decode_tok_s_median"] / a_speed["decode_tok_s_median"],
        "peak_gpu_bytes": peak,
        "peak_window": "reset after preload, before parity prompts, read after",
        "vs_A": per,
        "axes": {
            "stored_size": "unchanged: 9,605,993,972 B canonical SANA form",
            "resident_memory": "dense-sized by design (resolved BF16 "
                               "tensors resident); separate axis from "
                               "stored size and from resident-small "
                               "tile/fused execution",
        },
    }
    with open("receipts/preload-measure-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    log("== PRELOAD DONE ==")


if __name__ == "__main__":
    main()
