"""Packaged-model fidelity (GePeTto 11:03 ruling, Dec 9).

Loads the delivered package standalone (config skeleton +
states.bin/table/manifest decode, no checkpoint weights for the
packaged model), runs the 4 reference prompts greedily, and
compares tokens + first-step logits against the dense reference
loaded separately in-process for logits only (no speed benchmark).
Also captures: 60 unexpected-key accounting evidence (skeleton
self_attn params per layer, manifest shapes/hashes for the
unexpected keys, hash equality vs candidate shared-KV source
layers) and lm_head tie evidence (config + data_ptr identity).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/sana")
from sana.torch_layer import SharedTable, _pack_words, _unpack_values

PKG = Path("/root/pkg")
MODEL = "/root/model"
PROMPTS = ["The capital of France is", "Water is made of hydrogen and",
           "def fibonacci(n):", "The mitochondria is known as the"]
NTOK = 12

manifest = json.load(open(PKG / "manifest.json"))
table = np.load(PKG / "table.npy")
table_t = SharedTable(table).bf16.cuda()
states = (PKG / "states.bin").read_bytes()
print(f"package: {len(manifest['tensors'])} tensors, states {len(states)} B", flush=True)

config = AutoConfig.from_pretrained(MODEL)
tcfg = config.text_config if hasattr(config, "text_config") else config
cfg_evidence = {
    "tie_word_embeddings_top": getattr(config, "tie_word_embeddings", None),
    "tie_word_embeddings_text": getattr(tcfg, "tie_word_embeddings", None),
    "num_hidden_layers": getattr(tcfg, "num_hidden_layers", None),
    "num_kv_shared_layers": getattr(tcfg, "num_kv_shared_layers", None),
    "layer_types": getattr(tcfg, "layer_types", None),
}

model = AutoModelForCausalLM.from_config(
    config, dtype=torch.bfloat16, attn_implementation="eager")
skel_keys = set(model.state_dict().keys())

# Skeleton self_attn params per language layer (evidence for 60 keys)
attn_params = {}
for L in range(35):
    pref = f"model.language_model.layers.{L}.self_attn."
    attn_params[str(L)] = sorted(k[len(pref):] for k in skel_keys if k.startswith(pref))

sd = {}
for i, t in enumerate(manifest["tensors"]):
    packed = states[t["offset"]:t["offset"] + t["bytes"]]
    n = int(np.prod(t["shape"])) if t["shape"] else 1
    words = _pack_words(packed).cuda()
    out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    CH = 1 << 24
    for v0 in range(0, n, CH):
        cnt = min(CH, n - v0)
        ranks = _unpack_values(words, v0, cnt)
        out[v0:v0 + cnt] = table_t[ranks]
        del ranks
    del words
    sd[t["name"]] = out.reshape(t["shape"]).contiguous()
    del out
    if i % 200 == 0:
        torch.cuda.empty_cache()
    if i % 500 == 0:
        print(f"decoded {i}/{len(manifest['tensors'])}", flush=True)

missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
print("missing:", missing, "unexpected:", len(unexpected), flush=True)

# 60-key accounting: manifest evidence + hash equality vs other layers
by_name = {t["name"]: t for t in manifest["tensors"]}
unexp_evidence = []
for name in unexpected:
    t = by_name.get(name, {})
    parts = name.split(".")
    L = int(parts[3]); kind = parts[5]
    # candidate KV-share sources: same-kind tensor in earlier layers
    same_hash_layers = [int(o.split(".")[3]) for o, ot in by_name.items()
                        if o.endswith(f".self_attn.{kind}.weight")
                        and ot.get("sha256") == t.get("sha256")
                        and o != name]
    unexp_evidence.append({
        "name": name, "shape": t.get("shape"), "values": t.get("values"),
        "sha256": t.get("sha256"), "identical_hash_layers": same_hash_layers,
        "in_skeleton_state_dict": name in skel_keys,
    })
del sd
torch.cuda.empty_cache()

model.tie_weights()
lm = model.get_output_embeddings()
emb = model.get_input_embeddings()
tie_evidence = {
    "lm_head_weight_is_embed_weight": lm.weight is emb.weight,
    "lm_head_data_ptr": lm.weight.data_ptr(),
    "embed_data_ptr": emb.weight.data_ptr(),
    "lm_head_in_manifest": "lm_head.weight" in by_name,
    "embed_in_manifest": "model.language_model.embed_tokens.weight" in by_name,
}
model = model.cuda().eval()
tok = AutoTokenizer.from_pretrained(MODEL)

pkg_results = {}
with torch.no_grad():
    for p in PROMPTS:
        inputs = tok(p, return_tensors="pt").to("cuda")
        logits = model(**inputs).logits[0, -1].float().cpu()
        out = model.generate(**inputs, max_new_tokens=NTOK, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        gen = out[0][inputs["input_ids"].shape[1]:].tolist()
        pkg_results[p] = {"logits": logits, "gen": gen,
                          "text": tok.decode(gen, skip_special_tokens=True)}
        print("PKG", repr(p), gen, flush=True)

# Dense reference for logits/tokens only (no speed measurement)
ref = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="eager").eval()
per_prompt = {}
all_ok = True
with torch.no_grad():
    for p in PROMPTS:
        inputs = tok(p, return_tensors="pt").to("cuda")
        rlogits = ref(**inputs).logits[0, -1].float().cpu()
        out = ref.generate(**inputs, max_new_tokens=NTOK, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        rgen = out[0][inputs["input_ids"].shape[1]:].tolist()
        d = (pkg_results[p]["logits"] - rlogits).abs()
        eq = pkg_results[p]["gen"] == rgen
        top1 = int(pkg_results[p]["logits"].argmax()) == int(rlogits.argmax())
        all_ok = all_ok and eq and top1
        per_prompt[p] = {
            "gen_tokens_equal": eq,
            "top1_agree": top1,
            "logit_max_abs_diff": float(d.max()),
            "logit_mean_abs_diff": float(d.mean()),
            "pkg_gen": pkg_results[p]["gen"],
            "ref_gen": rgen,
            "pkg_text": pkg_results[p]["text"],
            "ref_text": tok.decode(rgen, skip_special_tokens=True),
        }
        print("CMP", repr(p), eq, float(d.max()), float(d.mean()), flush=True)

receipt = {
    "what": "packaged-model fidelity: standalone package decode vs dense reference logits/tokens (no speed benchmark)",
    "prompts": PROMPTS, "gen_tokens_compared": NTOK,
    "per_prompt": per_prompt,
    "fidelity_pass": bool(all_ok),
    "missing": missing, "unexpected_count": len(unexpected),
    "unexpected_keys": unexpected,
    "unexpected_key_evidence": unexp_evidence,
    "skeleton_self_attn_params_by_layer": attn_params,
    "config_evidence": cfg_evidence,
    "lm_head_tie_evidence": tie_evidence,
    "package_tensors": len(manifest["tensors"]),
    "states_bytes": len(states),
}
json.dump(receipt, open("/root/sana/receipts/package-fidelity-dec9.json", "w"), indent=2)
print("FIDELITY", "PASS" if all_ok else "FAIL", flush=True)
