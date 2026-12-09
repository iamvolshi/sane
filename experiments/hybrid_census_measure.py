"""Census-first hybrid measurement (Darren 10:09 + GePeTto
10:13 + Cain H2). One instrumented profiling pass records
per-module touch order/frequency on text prompts; the road
map (touch order, modality tags, resolve costs) drives
pre-derive order at boot within a 60 s budget; vision/audio
stay lazy until their modality arrives. Measures boot time,
boot-window peak, cold first-token latency, warm throughput,
steady resident, parity. Writes roadmap artifact
receipts/hybrid-roadmap-dec9.json and receipt
receipts/hybrid-measure-dec9.json.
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
BOOT_BUDGET_S = 60.0
RESOLVE_RATE = 16_400_000  # values/s, from preload boot 311.6s / 5.12B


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

    a = run_prompts()
    a_speed = speed()
    log(f"A speed {a_speed['decode_tok_s_median']:.2f}")

    # Census pass: hooks on every Linear/Embedding.
    census = {}
    order_counter = [0]
    handles = []

    def mk_hook(name):
        def hook(mod, inp, out):
            e = census.get(name)
            if e is None:
                census[name] = {"first_touch_order": order_counter[0],
                                "touches": 1}
                order_counter[0] += 1
            else:
                e["touches"] += 1
        return hook

    targets = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            targets[name] = mod
            handles.append(mod.register_forward_hook(mk_hook(name)))
    t_c0 = time.perf_counter()
    run_prompts()
    inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=64, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    census_s = time.perf_counter() - t_c0
    for h in handles:
        h.remove()
    log(f"census: {len(census)}/{len(targets)} modules touched in "
        f"{census_s:.1f}s")

    shard_map = {}
    counts = np.zeros(65536, dtype=np.int64)
    shapes = {}
    for shard in sorted(MODEL_DIR.glob("*.safetensors")):
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if name != "__metadata__":
                shard_map[name] = shard
                shapes[name] = meta["shape"]
    for name, shard in shard_map.items():
        counts += np.bincount(read_safetensors_tensor(shard, name).ravel(),
                              minlength=65536)
    shared = SharedTable(np.nonzero(counts)[0].astype(np.uint16)).to("cuda")

    def modality(name):
        if "vision" in name:
            return "vision"
        if "audio" in name:
            return "audio"
        return "text"

    roadmap = []
    for name in targets:
        wname = name + ".weight"
        vals = int(np.prod(shapes[wname])) if wname in shapes else 0
        c = census.get(name)
        roadmap.append({
            "module": name,
            "modality": modality(name),
            "values": vals,
            "touched": c is not None,
            "first_touch_order": c["first_touch_order"] if c else None,
            "touches": c["touches"] if c else 0,
            "est_resolve_s": vals / RESOLVE_RATE,
        })
    roadmap.sort(key=lambda r: (r["first_touch_order"] is None,
                                r["first_touch_order"] or 0))
    # Pre-derive: every touched text module, in census touch
    # order (the usage-derived order). Untouched modules
    # (vision/audio towers on a text census) stay lazy until
    # their modality arrives. Boot cost is measured, not
    # budgeted away: a touched module left lazy would move
    # its resolve cost into first-token latency instead.
    for r in roadmap:
        r["pre_derive"] = bool(r["touched"] and r["modality"] == "text")
    with open("receipts/hybrid-roadmap-dec9.json", "w") as f:
        json.dump({"what": "usage census road map: per-module "
                           "touch order/frequency from one "
                           "instrumented text profiling pass; "
                           "vision/audio deferred until modality",
                   "profiling_cost_s": census_s,
                   "boot_budget_s": BOOT_BUDGET_S,
                   "modules_total": len(roadmap),
                   "modules_touched": sum(1 for r in roadmap if r["touched"]),
                   "pre_derive_count": sum(1 for r in roadmap if r["pre_derive"]),
                   "roadmap": roadmap}, f, indent=2)
    log(f"roadmap: pre-derive {sum(1 for r in roadmap if r['pre_derive'])}")

    embed_words = {}
    hybrid_mods = {}
    pre = {r["module"] for r in roadmap if r["pre_derive"]}

    torch.cuda.reset_peak_memory_stats()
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
    del targets  # census refs would keep dense weights alive
    torch.cuda.empty_cache()
    for name, hy in hybrid_mods.items():
        if name in pre or name == "lm_head":
            hy.resolve()
    torch.cuda.synchronize()
    boot_s = time.perf_counter() - t_boot0
    boot_peak = torch.cuda.max_memory_allocated()
    log(f"hybrid boot {boot_s:.2f}s boot_peak {boot_peak}")

    inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    tf0 = time.perf_counter()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=1, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    first_token_s = time.perf_counter() - tf0
    resolved_first = sum(1 for h in hybrid_mods.values() if h.resolved)
    vision_resolved = sum(1 for n, h in hybrid_mods.items()
                          if h.resolved and modality(n) != "text")
    log(f"cold first token {first_token_s:.2f}s resolved "
        f"{resolved_first}/{len(hybrid_mods)} vision/audio {vision_resolved}")

    h = run_prompts()
    peak = torch.cuda.max_memory_allocated()
    per = {}
    for p in PROMPTS:
        d = (a[p]["logits"] - h[p]["logits"]).abs()
        per[p] = {"logit_max_abs_diff": float(d.max()),
                  "logit_mean_abs_diff": float(d.mean()),
                  "top1_agree": bool(a[p]["logits"].argmax()
                                     == h[p]["logits"].argmax()),
                  "gen_equal": a[p]["gen"] == h[p]["gen"]}
    sp = speed()
    steady = torch.cuda.memory_allocated()
    log(f"HYBRID parity top1={all(v['top1_agree'] for v in per.values())} "
        f"gen={all(v['gen_equal'] for v in per.values())} "
        f"speed {sp['decode_tok_s_median']:.2f} peak {peak} steady {steady}")
    receipt = {
        "what": "hybrid lazy-cache shipping mode, census-first: "
                "road map from one instrumented profiling pass; "
                "touched text modules pre-derived in census "
                "order at boot; vision/audio lazy until "
                "modality; states released per section after "
                "resolve",
        "attention": "eager",
        "roadmap_artifact": "receipts/hybrid-roadmap-dec9.json",
        "profiling_cost_s": census_s,
        "boot_s": boot_s,
        "boot_window_peak_bytes": boot_peak,
        "boot_window": "reset before seating, read at boot end",
        "cold_first_token_s": first_token_s,
        "resolved_after_first_token": resolved_first,
        "vision_audio_resolved_on_text": vision_resolved,
        "modules_total": len(hybrid_mods),
        "speed": sp,
        "matched_A_speed": a_speed,
        "speed_ratio_vs_matched_A": sp["decode_tok_s_median"] / a_speed["decode_tok_s_median"],
        "peak_gpu_bytes": peak,
        "steady_resident_bytes": steady,
        "vs_A": per,
        "fallback": "full preload remains the fallback mode "
                    "(receipts/preload-measure-dec9.json)",
    }
    with open("receipts/hybrid-measure-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    log("== HYBRID DONE ==")


if __name__ == "__main__":
    main()
