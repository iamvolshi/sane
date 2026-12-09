"""Full-model native parity + generation on the GPU box.

1. Load reference Nemotron (transformers, BF16, CUDA).
2. Capture reference logits + greedy generation on fixed prompts.
3. Replace every nn.Linear / nn.Embedding weight in the language
   model with SANA state-addressed modules seated from the exact
   BF16 codes (shared table, counted once).
4. Capture SANA logits + generation under matched conditions.
5. Receipt: per-prompt logit max diff, top-1 agreement, generated
   token equality, peak GPU memory for both, stored-form bytes.

Run on box: python3 experiments/box_full_model.py /root/model > receipts/box-full-model.json
"""
import gc
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable

model_dir = Path(sys.argv[1])
PROMPTS = [
    "The capital of France is",
    "Water is made of hydrogen and",
    "def fibonacci(n):",
    "The mitochondria is known as the",
]

def load_table_and_codes():
    shards = sorted(model_dir.glob("*.safetensors"))
    counts = np.zeros(65536, dtype=np.int64)
    for shard in shards:
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if name != "__metadata__" and meta["dtype"] == "BF16":
                codes = read_safetensors_tensor(shard, name)
                counts += np.bincount(codes.ravel(), minlength=65536)
    table = np.nonzero(counts)[0].astype(np.uint16)
    return table, shards

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.perf_counter()
    table, shards = load_table_and_codes()
    table_hash = hashlib.sha256(table.astype("<u2").tobytes()).hexdigest()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def run_all(tag):
        torch.cuda.reset_peak_memory_stats()
        out = {}
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            with torch.no_grad():
                logits = model(ids).logits[0, -1].float().cpu().numpy()
                gen = model.generate(ids, max_new_tokens=48, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            out[p] = {"logits": logits,
                      "gen_tokens": gen[0, ids.shape[1]:].cpu().tolist(),
                      "gen_text": tok.decode(gen[0, ids.shape[1]:],
                                             skip_special_tokens=True)}
        peak = torch.cuda.max_memory_allocated()
        return out, peak

    print("reference run...", flush=True)
    ref, ref_peak = run_all("reference")
    print("reference done; swapping in SANA modules...", flush=True)

    # Swap in SANA modules.
    shard_map = {}
    for shard in shards:
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if name != "__metadata__":
                shard_map[name] = (shard, meta)

    shared = SharedTable(table).to("cuda")
    replaced = 0
    state_bytes = 0
    not_represented = []
    tied_codes = {}  # id(Parameter) -> codes, for tied weights (lm_head)
    def swap(module, prefix=""):
        nonlocal replaced, state_bytes
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            wname = full + ".weight"
            if isinstance(child, nn.Linear) and wname not in shard_map \
                    and id(child.weight) in tied_codes:
                # Tied weight (lm_head shares embed_tokens weight):
                # seat from the same codes so the head also resolves
                # natively and no dense copy stays resident.
                if type(child).forward is not nn.Linear.forward:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": f"custom Linear forward {type(child).__name__}"})
                    continue
                codes = tied_codes[id(child.weight)]
                bias = child.bias.detach().clone() if child.bias is not None else None
                sana = SanaLinear.from_codes(codes, shared, bias=bias)
                state_bytes += len(sana.words.numpy().tobytes())
                setattr(module, name, sana.cuda())
                replaced += 1
                continue
            if isinstance(child, nn.Linear) and wname in shard_map:
                shard, meta = shard_map[wname]
                if meta["dtype"] != "BF16":
                    not_represented.append({"tensor": wname, "dtype": meta["dtype"]})
                    continue
                # Preserve operator semantics: only replace modules
                # whose forward is the plain nn.Linear forward. A
                # subclass with custom forward behavior would be
                # silently changed by replacement (Dec 9 defect
                # class); record it instead of replacing.
                if type(child).forward is not nn.Linear.forward:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": f"custom Linear forward {type(child).__name__}"})
                    continue
                codes = read_safetensors_tensor(shard, wname)
                bias = child.bias.detach().clone() if child.bias is not None else None
                sana = SanaLinear.from_codes(codes, shared, bias=bias)
                state_bytes += len(sana.words.numpy().tobytes())
                setattr(module, name, sana.cuda())
                replaced += 1
            elif isinstance(child, nn.Embedding) and wname in shard_map:
                shard, meta = shard_map[wname]
                if meta["dtype"] != "BF16":
                    not_represented.append({"tensor": wname, "dtype": meta["dtype"]})
                    continue
                # Scaled embeddings (Gemma4TextScaledWordEmbedding)
                # multiply output by scalar_embed_scale; preserve
                # it. Any other custom embedding forward is not
                # replaced silently.
                scale = getattr(child, "scalar_embed_scale", 1.0)
                if type(child).forward is not nn.Embedding.forward \
                        and scale == 1.0:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": f"custom Embedding forward {type(child).__name__}"})
                    continue
                codes = read_safetensors_tensor(shard, wname)
                tied_codes[id(child.weight)] = codes
                sana = SanaEmbedding.from_codes(codes, shared,
                                                scale=float(scale))
                state_bytes += len(sana.words.numpy().tobytes())
                setattr(module, name, sana.cuda())
                replaced += 1
            else:
                swap(child, full + ".")

    swap(model)
    gc.collect(); torch.cuda.empty_cache()
    sana_modules = [m for m in model.modules()
                    if isinstance(m, (SanaLinear, SanaEmbedding))]
    ptrs = {m.table.data_ptr() for m in sana_modules}
    sharing_ok = len(ptrs) == 1 and len(sana_modules) > 1
    sana_out, sana_peak = run_all("sana")

    per_prompt = {}
    for p in PROMPTS:
        r, s = ref[p], sana_out[p]
        diff = np.abs(r["logits"] - s["logits"])
        per_prompt[p] = {
            "logit_max_abs_diff": float(diff.max()),
            "logit_mean_abs_diff": float(diff.mean()),
            "top1_agree": bool(np.argmax(r["logits"]) == np.argmax(s["logits"])),
            "gen_tokens_equal": r["gen_tokens"] == s["gen_tokens"],
            "ref_gen_text": r["gen_text"],
            "sana_gen_text": s["gen_text"],
        }
    # First native token (Darren's keepsake, Dec 9 3:04 AM EST):
    # first generated token of the first prompt under SANA.
    import datetime
    first_prompt = PROMPTS[0]
    first_tok_id = sana_out[first_prompt]["gen_tokens"][0]
    first_token = {
        "token_id": int(first_tok_id),
        "token_text": tok.decode([first_tok_id]),
        "prompt": first_prompt,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "parity_at_moment": per_prompt[first_prompt],
    }
    raw_path = Path("receipts/box-raw-generation.txt")
    raw_path.parent.mkdir(exist_ok=True)
    with open(raw_path, "w") as f:
        for p in PROMPTS:
            f.write(f"PROMPT: {p}\n")
            f.write(f"REFERENCE TOKENS: {ref[p]['gen_tokens']}\n")
            f.write(f"REFERENCE TEXT: {ref[p]['gen_text']}\n")
            f.write(f"SANA TOKENS: {sana_out[p]['gen_tokens']}\n")
            f.write(f"SANA TEXT: {sana_out[p]['gen_text']}\n\n")

    receipt = {
        "first_native_token": first_token,
        "what": "full-model native parity + generation vs original Nemotron operator, matched conditions (BF16, CUDA, greedy)",
        "table_values": int(len(table)), "table_sha256": table_hash,
        "modules_replaced": replaced,
        "shared_table_storage_verified": sharing_ok,
        "shared_table_module_count": len(sana_modules),
        "not_represented": not_represented,
        "stored_form": {
            "state_bytes_words_padded": state_bytes,
            "shared_table": shared.accounting(),
            "table_allocations": "one canonical table + one f32 lookup buffer, shared by all modules (storage-sharing verified in receipt)",
            "note": "Stored footprint; peak execution memory reported separately below.",
        },
        "peak_gpu_bytes": {"reference": int(ref_peak), "sana": int(sana_peak)},
        "per_prompt": per_prompt,
        "all_top1_agree": all(v["top1_agree"] for v in per_prompt.values()),
        "all_gen_equal": all(v["gen_tokens_equal"] for v in per_prompt.values()),
        "seconds": time.perf_counter() - t0,
    }
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()
