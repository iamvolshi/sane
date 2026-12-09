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
    # Pass 1 (Cain B3): collect tied-weight codes before any
    # replacement, so seating never depends on visit order.
    tied_codes = {}  # id(Parameter) -> codes
    for mname, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            wname = mname + ".weight"
            if wname in shard_map and shard_map[wname][1]["dtype"] == "BF16":
                tied_codes[id(mod.weight)] = read_safetensors_tensor(
                    shard_map[wname][0], wname)
    replaced_param_ids = set()

    def seat_linear(module, name, child, codes, wname):
        nonlocal replaced, state_bytes
        bias = child.bias.detach().clone() if child.bias is not None else None
        sana = SanaLinear.from_codes(codes, shared, bias=bias)
        state_bytes += len(sana.words.numpy().tobytes())
        replaced_param_ids.add(id(child.weight))
        if child.bias is not None:
            replaced_param_ids.add(id(child.bias))
        setattr(module, name, sana.cuda())
        replaced += 1

    def swap(module, prefix=""):
        nonlocal replaced, state_bytes
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            wname = full + ".weight"
            if isinstance(child, nn.Linear):
                if type(child).forward is not nn.Linear.forward:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": f"custom Linear forward {type(child).__name__}"})
                    continue
                if wname in shard_map:
                    shard, meta = shard_map[wname]
                    if meta["dtype"] != "BF16":
                        not_represented.append(
                            {"tensor": wname, "dtype": meta["dtype"]})
                        continue
                    seat_linear(module, name, child,
                                tied_codes[id(child.weight)], wname)
                elif id(child.weight) in tied_codes:
                    # Tied weight (lm_head shares embed_tokens
                    # weight): seat from the same codes.
                    seat_linear(module, name, child,
                                tied_codes[id(child.weight)], wname)
                else:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": "weight absent from checkpoint and untied"})
                    continue
            elif isinstance(child, nn.Embedding):
                if wname not in shard_map:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": "weight absent from checkpoint"})
                    continue
                shard, meta = shard_map[wname]
                if meta["dtype"] != "BF16":
                    not_represented.append(
                        {"tensor": wname, "dtype": meta["dtype"]})
                    continue
                # Preserve operator semantics exactly (Cain B3):
                # plain forward, or the known scaled-embedding
                # pattern (output x scalar_embed_scale) with no
                # max_norm renormalization. Anything else is
                # recorded, never silently replaced. The seated
                # module is then verified against the original
                # operator on probe ids; any mismatch reverts.
                scale = getattr(child, "scalar_embed_scale", 1.0)
                plain = type(child).forward is nn.Embedding.forward
                scaled = type(child).__name__.endswith("ScaledWordEmbedding")
                if getattr(child, "max_norm", None) is not None:
                    not_represented.append(
                        {"tensor": wname, "reason": "max_norm renorm in forward"})
                    continue
                if not plain and not scaled:
                    not_represented.append(
                        {"tensor": wname,
                         "reason": f"custom Embedding forward {type(child).__name__}"})
                    continue
                codes = tied_codes[id(child.weight)]
                sana = SanaEmbedding.from_codes(codes, shared,
                                                scale=float(scale)).cuda()
                probe = torch.tensor(
                    [[0, 1, codes.shape[0] // 2, codes.shape[0] - 1]],
                    device="cuda")
                with torch.no_grad():
                    want = child(probe)
                    got = sana(probe)
                if not torch.equal(want, got):
                    not_represented.append(
                        {"tensor": wname,
                         "reason": "seated embedding failed operator verification"})
                    continue
                state_bytes += len(sana.words.numpy().tobytes())
                replaced_param_ids.add(id(child.weight))
                setattr(module, name, sana)
                replaced += 1
            else:
                swap(child, full + ".")

    swap(model)
    # Dense-retained accounting (Cain B4): every parameter not
    # seated through SANA, by name and bytes. Biases of seated
    # linears are retained dense and counted here too (they are
    # parameters of the SANA module, not state-addressed).
    dense_retained = []
    for pname, p in model.named_parameters():
        if id(p) not in replaced_param_ids or pname.endswith(".bias"):
            dense_retained.append(
                {"tensor": pname, "bytes": int(p.numel() * p.element_size()),
                 "dtype": str(p.dtype)})
    dense_retained_bytes = sum(d["bytes"] for d in dense_retained)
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
        # Receipt-build time, not token-generation time (Cain B5).
        "receipt_built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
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
            "dense_retained_bytes": dense_retained_bytes,
            "dense_retained": dense_retained,
            "tied_state_counted_once": "lm_head resolves the same seated states as embed_tokens; its packed words are the same tensor's words counted in state_bytes per module seat. See codec receipt for the once-counted total.",
            "note": "Stored footprint; peak execution memory reported separately below. state_bytes counts packed words per module seat; dense_retained counts every parameter not state-addressed (biases, norms, unrepresented tensors).",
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
