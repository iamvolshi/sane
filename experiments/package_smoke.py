"""Package-load smoke test WITHOUT the dense checkpoint weights.

Builds the model skeleton from config only (meta device), then
materializes every tensor from the package (states.bin +
table.npy + manifest.json): packed 15-bit ranks -> shared BF16
table -> BF16 tensor. Generates greedily and checks the first
token against the known reference (" France", 7001, for the
capital prompt). Config/tokenizer files are read from the model
dir; no checkpoint weight file is opened.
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
MODEL = sys.argv[1] if len(sys.argv) > 1 else "/root/model"

manifest = json.load(open(PKG / "manifest.json"))
table = np.load(PKG / "table.npy")
table_t = SharedTable(table).bf16.cuda()
states = (PKG / "states.bin").read_bytes()
print(f"package: {len(manifest['tensors'])} tensors, "
      f"states {len(states)} B, table {table.shape}", flush=True)

config = AutoConfig.from_pretrained(MODEL)
# CPU skeleton from config only: real buffers (rotary etc.) are
# computed by constructors; every weight is overwritten from the
# package below. No checkpoint weight file is opened.
model = AutoModelForCausalLM.from_config(
    config, dtype=torch.bfloat16, attn_implementation="eager")

sd = {}
for i, t in enumerate(manifest["tensors"]):
    packed = states[t["offset"]:t["offset"] + t["bytes"]]
    n = int(np.prod(t["shape"]))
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
print("missing:", missing[:10], "unexpected:", unexpected[:10], flush=True)
model.tie_weights()
model = model.cuda().eval()
tok = AutoTokenizer.from_pretrained(MODEL)
inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=8, do_sample=False,
                         pad_token_id=tok.eos_token_id)
gen = out[0][inputs["input_ids"].shape[1]:].tolist()
print("generated ids:", gen)
print("text:", tok.decode(gen, skip_special_tokens=True))
ok = gen and gen[0] == 7001
print("SMOKE", "PASS" if ok else "FAIL")
json.dump({"first_token": gen[0] if gen else None, "generated": gen,
           "pass": bool(ok), "missing": missing, "unexpected": unexpected},
          open("/root/sana/receipts/package-smoke-dec9.json", "w"), indent=2)
