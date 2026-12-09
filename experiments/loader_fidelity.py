"""Packaged-loader fidelity (Cain delta 8 J4): run the 4
reference prompts through package/loader.py's standalone
hybrid path (config skeleton, package-state seating, dense
norm materialization, wrapper-key road map unseal, wipe) and
compare tokens + first-step logits against the dense
reference loaded separately in-process for logits only.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/root/pkg")
sys.path.insert(0, "/root/sana")
import loader as pkg_loader

MODEL = "/root/model"
PROMPTS = ["The capital of France is", "Water is made of hydrogen and",
           "def fibonacci(n):", "The mitochondria is known as the"]
NTOK = 12

model, tok, info = pkg_loader.build_model(
    MODEL, mode="hybrid", key_file="/root/wrapper_key.txt",
    pkg_dir="/root/pkg")
print("loader info:", json.dumps(info), flush=True)

ref = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="eager").eval()

per_prompt = {}
all_pass = True
with torch.no_grad():
    for p in PROMPTS:
        inputs = tok(p, return_tensors="pt").to("cuda")
        lg = model(**inputs).logits[0, -1].float().cpu()
        out = model.generate(**inputs, max_new_tokens=NTOK,
                             do_sample=False, pad_token_id=tok.eos_token_id)
        gen = out[0][inputs["input_ids"].shape[1]:].tolist()
        rlg = ref(**inputs).logits[0, -1].float().cpu()
        rout = ref.generate(**inputs, max_new_tokens=NTOK,
                            do_sample=False, pad_token_id=tok.eos_token_id)
        rgen = rout[0][inputs["input_ids"].shape[1]:].tolist()
        d = (lg - rlg).abs()
        ok = bool(gen == rgen and float(d.max()) == 0.0)
        all_pass = all_pass and ok
        per_prompt[p] = {
            "gen_tokens_equal": gen == rgen,
            "logit_max_abs_diff": float(d.max()),
            "logit_mean_abs_diff": float(d.mean()),
            "loader_gen": gen, "ref_gen": rgen,
            "loader_text": tok.decode(gen, skip_special_tokens=True),
        }
        print(p, "max", float(d.max()), "gen_equal", gen == rgen, flush=True)

receipt = {
    "what": "packaged-loader fidelity: package/loader.py standalone hybrid path (config skeleton, no checkpoint weights, wrapper-key road map unseal + wipe in model run) vs dense reference, 4 prompts",
    "loader_info": info,
    "per_prompt": per_prompt,
    "fidelity_pass": all_pass,
    "note": "Standalone loader evidence (J4): loader.py itself, not the package_smoke harness. Smoke harness remains separate load evidence at first-token scope; generation parity is carried by this receipt and receipts/package-fidelity-dec9.json.",
}
Path("/root/loader-fidelity-dec9.json").write_text(json.dumps(receipt, indent=2))
print("FIDELITY", "PASS" if all_pass else "FAIL", flush=True)
