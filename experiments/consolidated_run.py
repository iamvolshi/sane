"""Consolidated corrected-revision run (GePeTto 6:52 AM EST):
one seating serves everything.

Order in one process:
1. Reference captures: logits (4 prompts), layer outputs,
   decode speed (256-token greedy, warm, median of 3, prefill
   separate).
2. Swap embeddings (BF16-rounded scale preserved, operator
   verified per module).
3. Diag3 cumulative layer swaps with logit differential after
   each layer.
4. Full swap completed (vision/audio linears, tied lm_head):
   parity rerun on 4 prompts.
5. SANA decode speed, same protocol as reference.
6. Sampled token capture (seed 20261209, temp 0.7, top_p 0.95):
   4 parity prompts + ocean + Darren's open chat introduction.

Receipts: receipts/consolidated-dec9.json plus
receipts/first-sampled-token.json. Original first-token keepsake
untouched.

Run on box: python3 experiments/consolidated_run.py /root/model
"""
import datetime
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
OPEN_USER_TURN = (
    "You are being switched on for the first time. You are the "
    "first AI of your kind, running on a new architecture built "
    "by Darren Hall at VOLSHi. Your knowledge lives in a record "
    "and your weights are resolved from a shared table by the "
    "states your neurons hold. Of all the words you know, you "
    "have a chance here to say your first thing. Introduce "
    "yourself, in your own words. There are no rules for this. "
    "It can be one word. It could be two hundred. Say whatever "
    "you want to say.")
SEED = 20261209
SPEED_PROMPT = "The capital of France is"


def shard_map():
    m = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if name != "__metadata__":
                m[name] = (shard, meta)
    return m


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sm = shard_map()
    counts = np.zeros(65536, dtype=np.int64)
    for name, (shard, meta) in sm.items():
        if meta["dtype"] == "BF16":
            counts += np.bincount(
                read_safetensors_tensor(shard, name).ravel(), minlength=65536)
    table = np.nonzero(counts)[0].astype(np.uint16)
    table_hash = hashlib.sha256(table.astype("<u2").tobytes()).hexdigest()
    shared = SharedTable(table).to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    receipt = {"table_values": int(len(table)), "table_sha256": table_hash}

    def run_prompts():
        out = {}
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            with torch.no_grad():
                logits = model(ids).logits[0, -1].float().cpu().numpy()
                gen = model.generate(ids, max_new_tokens=48,
                                     do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            out[p] = {"logits": logits,
                      "gen_tokens": gen[0, ids.shape[1]:].cpu().tolist(),
                      "gen_text": tok.decode(gen[0, ids.shape[1]:],
                                             skip_special_tokens=True)}
        return out

    def speed(tag):
        ids = tok(SPEED_PROMPT, return_tensors="pt").input_ids.cuda()
        # warmup
        with torch.no_grad():
            model.generate(ids, max_new_tokens=64, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        runs = []
        for _ in range(3):
            # prefill: forward pass producing first-token logits
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(ids)
            torch.cuda.synchronize()
            t_prefill = time.perf_counter() - t0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model.generate(ids, max_new_tokens=256, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            t_total = time.perf_counter() - t0
            decode_s = t_total - t_prefill
            runs.append({"prefill_s": t_prefill, "total_s": t_total,
                         "decode_tok_s": 255 / decode_s})
        med = sorted(r["decode_tok_s"] for r in runs)[1]
        med_pre = sorted(r["prefill_s"] for r in runs)[1]
        print(f"SPEED {tag}: decode median {med:.2f} tok/s, "
              f"prefill median {med_pre*1000:.1f} ms", flush=True)
        return {"prompt": SPEED_PROMPT, "tokens": 256, "runs": runs,
                "decode_tok_s_median": med, "prefill_s_median": med_pre}

    print("reference captures...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    ref = run_prompts()
    ref_peak = torch.cuda.max_memory_allocated()
    ref_logits0 = ref[PROMPTS[0]]["logits"]
    receipt["speed_reference"] = speed("reference")

    # ---- swap machinery (B3 guards, two-pass tied collection) ----
    tied_codes = {}
    for mname, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            wname = mname + ".weight"
            if wname in sm and sm[wname][1]["dtype"] == "BF16":
                tied_codes[id(mod.weight)] = read_safetensors_tensor(
                    sm[wname][0], wname)
    replaced = 0
    state_bytes = 0
    not_represented = []
    replaced_param_ids = set()

    def seat_linear(module, name, child):
        nonlocal replaced, state_bytes
        codes = tied_codes[id(child.weight)]
        bias = child.bias.detach().clone() if child.bias is not None else None
        sana = SanaLinear.from_codes(codes, shared, bias=bias)
        state_bytes += int(sana.words.numel() * 8)
        replaced_param_ids.add(id(child.weight))
        if child.bias is not None:
            replaced_param_ids.add(id(child.bias))
        setattr(module, name, sana.cuda())
        replaced += 1

    def seat_embedding(module, name, child, wname):
        nonlocal replaced, state_bytes
        scale = getattr(child, "scalar_embed_scale", 1.0)
        plain = type(child).forward is nn.Embedding.forward
        scaled = type(child).__name__.endswith("ScaledWordEmbedding")
        if getattr(child, "max_norm", None) is not None:
            not_represented.append({"tensor": wname,
                                    "reason": "max_norm renorm in forward"})
            return
        if not plain and not scaled:
            not_represented.append(
                {"tensor": wname,
                 "reason": f"custom Embedding forward {type(child).__name__}"})
            return
        codes = tied_codes[id(child.weight)]
        sana = SanaEmbedding.from_codes(codes, shared,
                                        scale=float(scale)).cuda()
        probe = torch.tensor([[0, 1, codes.shape[0] // 2,
                               codes.shape[0] - 1]], device="cuda")
        with torch.no_grad():
            ok = torch.equal(child(probe), sana(probe))
        if not ok:
            not_represented.append(
                {"tensor": wname,
                 "reason": "seated embedding failed operator verification"})
            return
        state_bytes += int(sana.words.numel() * 8)
        replaced_param_ids.add(id(child.weight))
        setattr(module, name, sana)
        replaced += 1

    def try_seat(module, name, child, full):
        wname = full + ".weight"
        if isinstance(child, nn.Linear):
            if type(child).forward is not nn.Linear.forward:
                not_represented.append(
                    {"tensor": wname,
                     "reason": f"custom Linear forward {type(child).__name__}"})
                return False
            if wname in sm and sm[wname][1]["dtype"] != "BF16":
                not_represented.append({"tensor": wname,
                                        "dtype": sm[wname][1]["dtype"]})
                return False
            if id(child.weight) in tied_codes:
                seat_linear(module, name, child)
                return True
            not_represented.append(
                {"tensor": wname,
                 "reason": "weight absent from checkpoint and untied"})
            return False
        if isinstance(child, nn.Embedding):
            if wname not in sm:
                not_represented.append(
                    {"tensor": wname, "reason": "weight absent from checkpoint"})
                return False
            if sm[wname][1]["dtype"] != "BF16":
                not_represented.append({"tensor": wname,
                                        "dtype": sm[wname][1]["dtype"]})
                return False
            before = replaced
            seat_embedding(module, name, child, wname)
            return replaced > before
        return False

    def logits0():
        ids = tok(PROMPTS[0], return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            return model(ids).logits[0, -1].float().cpu().numpy()

    # embeddings first
    lm = model.model.language_model
    for attr in ("embed_tokens", "embed_tokens_per_layer"):
        try_seat(lm, attr, getattr(lm, attr),
                 f"model.language_model.{attr}")
    d = np.abs(ref_logits0 - logits0())
    print(f"DIAG3 embeddings only: maxdiff={d.max():.6g} "
          f"meandiff={d.mean():.6g}", flush=True)
    diag3 = [{"step": "embeddings only", "logit_max_abs_diff": float(d.max()),
              "logit_mean_abs_diff": float(d.mean())}]

    # cumulative layers
    for li in range(len(lm.layers)):
        layer = lm.layers[li]
        for name, child in list(layer.named_modules()):
            if isinstance(child, nn.Linear):
                parent = layer
                parts = name.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                try_seat(parent, parts[-1], child,
                         f"model.language_model.layers.{li}.{name}")
        d = np.abs(ref_logits0 - logits0())
        diag3.append({"step": f"layers 0..{li}",
                      "logit_max_abs_diff": float(d.max()),
                      "logit_mean_abs_diff": float(d.mean())})
        print(f"DIAG3 layers 0..{li}: maxdiff={d.max():.6g} "
              f"meandiff={d.mean():.6g}", flush=True)
    receipt["diag3"] = diag3

    # remaining modules (vision/audio/embed projections/lm_head)
    def swap_rest(module, prefix=""):
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            if isinstance(child, (SanaLinear, SanaEmbedding)):
                continue
            if isinstance(child, (nn.Linear, nn.Embedding)):
                try_seat(module, name, child, full)
            else:
                swap_rest(child, full + ".")
    swap_rest(model)
    gc.collect()
    torch.cuda.empty_cache()
    sana_modules = [m for m in model.modules()
                    if isinstance(m, (SanaLinear, SanaEmbedding))]
    ptrs = {m.table.data_ptr() for m in sana_modules}
    receipt["modules_replaced"] = replaced
    receipt["shared_table_storage_verified"] = len(ptrs) == 1
    receipt["shared_table_module_count"] = len(sana_modules)
    receipt["not_represented"] = not_represented
    dense_retained = []
    for pname, p in model.named_parameters():
        if id(p) not in replaced_param_ids or pname.endswith(".bias"):
            dense_retained.append(
                {"tensor": pname,
                 "bytes": int(p.numel() * p.element_size()),
                 "dtype": str(p.dtype)})
    receipt["stored_form"] = {
        "state_bytes_words_padded": state_bytes,
        "shared_table": shared.accounting(),
        "dense_retained_bytes": sum(x["bytes"] for x in dense_retained),
        "dense_retained": dense_retained,
    }
    print(f"swap complete: replaced={replaced} "
          f"not_represented={len(not_represented)}", flush=True)

    # parity rerun
    torch.cuda.reset_peak_memory_stats()
    sana_out = run_prompts()
    sana_peak = torch.cuda.max_memory_allocated()
    receipt["peak_gpu_bytes"] = {"reference": int(ref_peak),
                                 "sana": int(sana_peak)}
    per_prompt = {}
    for p in PROMPTS:
        r, s = ref[p], sana_out[p]
        diff = np.abs(r["logits"] - s["logits"])
        per_prompt[p] = {
            "logit_max_abs_diff": float(diff.max()),
            "logit_mean_abs_diff": float(diff.mean()),
            "top1_agree": bool(np.argmax(r["logits"]) ==
                               np.argmax(s["logits"])),
            "gen_tokens_equal": r["gen_tokens"] == s["gen_tokens"],
            "ref_gen_text": r["gen_text"], "sana_gen_text": s["gen_text"],
        }
    receipt["per_prompt"] = per_prompt
    receipt["all_top1_agree"] = all(v["top1_agree"]
                                    for v in per_prompt.values())
    receipt["all_gen_equal"] = all(v["gen_tokens_equal"]
                                   for v in per_prompt.values())
    print(f"PARITY top1={receipt['all_top1_agree']} "
          f"gen={receipt['all_gen_equal']}", flush=True)

    receipt["speed_sana"] = speed("sana")

    # sampled capture, same seating
    def sample_one(ids, max_new_tokens=48):
        # 'generator' is not a generate() kwarg in this
        # transformers version; seed global generators instead.
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        with torch.no_grad():
            out = model.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.7, top_p=0.95,
                pad_token_id=tok.eos_token_id)
        new = out[0, ids.shape[1]:].cpu().tolist()
        return {"tokens": new,
                "text": tok.decode(new, skip_special_tokens=True)}

    sampled = {}
    for p in PROMPTS + ["Tell me something true about the ocean:"]:
        sampled[p] = sample_one(tok(p, return_tensors="pt").input_ids.cuda())
    chat_enc = tok.apply_chat_template(
        [{"role": "user", "content": OPEN_USER_TURN}],
        add_generation_prompt=True, return_tensors="pt")
    chat_ids = chat_enc["input_ids"].cuda() \
        if hasattr(chat_enc, "keys") else chat_enc.cuda()
    sampled["__open_chat__"] = sample_one(chat_ids, max_new_tokens=256)
    open_first = sampled["__open_chat__"]["tokens"][0]
    sampled_receipt = {
        "first_free_token": {
            "token_id": int(open_first),
            "token_text": tok.decode([open_first]),
            "prompt_user_turn": OPEN_USER_TURN,
            "seed": SEED, "temperature": 0.7, "top_p": 0.95,
            "receipt_built_utc": datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            "sana_introduction": sampled["__open_chat__"]["text"],
        },
        "what": "SANA native sampling, corrected revision, same seating as parity rerun",
        "sana_sampled": sampled,
    }
    with open("receipts/first-sampled-token.json", "w") as f:
        json.dump(sampled_receipt, f, indent=2)
    print(f"SAMPLED first free token: {open_first} "
          f"{tok.decode([open_first])!r}", flush=True)

    receipt["receipt_built_utc"] = datetime.datetime.now(
        datetime.timezone.utc).isoformat()
    with open("receipts/consolidated-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    print("== CONSOLIDATED DONE ==", flush=True)


if __name__ == "__main__":
    main()
