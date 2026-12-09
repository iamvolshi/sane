"""Diag3: cumulative layer differential after the embedding-scale fix.

Swaps embeddings (scale preserved), then swaps decoder layers one
at a time cumulatively, comparing logits vs the reference after
each swap. First swap step whose logit diff exceeds float noise
names the next diverging module group. Finally swaps tied lm_head.

Run on box: python3 experiments/diag3_layers.py /root/model
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable

model_dir = Path(sys.argv[1])
PROMPT = "The capital of France is"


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
    shared = SharedTable(table).to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()

    def logits():
        with torch.no_grad():
            return model(ids).logits[0, -1].float().clone()

    ref = logits()
    print(f"reference top1={int(ref.argmax())}", flush=True)

    def report(tag):
        got = logits()
        d = (ref - got).abs()
        print(f"{tag}: logit maxdiff={d.max().item():.6g} "
              f"meandiff={d.mean().item():.6g} "
              f"top1={int(got.argmax())} agree={int(got.argmax()) == int(ref.argmax())}",
              flush=True)
        return d.max().item()

    lm = model.model.language_model
    tied = {}
    # embeddings, scale preserved
    for attr in ("embed_tokens", "embed_tokens_per_layer"):
        mod = getattr(lm, attr)
        wname = f"model.language_model.{attr}.weight"
        shard, meta = sm[wname]
        codes = read_safetensors_tensor(shard, wname)
        tied[id(mod.weight)] = codes
        scale = float(getattr(mod, "scalar_embed_scale", 1.0))
        setattr(lm, attr, SanaEmbedding.from_codes(codes, shared,
                                                   scale=scale).cuda())
        print(f"swapped {attr} scale={scale}", flush=True)
    report("embeddings only")

    # cumulative layer swaps
    layers = lm.layers
    for li in range(len(layers)):
        layer = layers[li]
        for name, child in list(layer.named_modules()):
            if isinstance(child, nn.Linear):
                wname = f"model.language_model.layers.{li}.{name}.weight"
                if wname not in sm:
                    continue
                shard, meta = sm[wname]
                codes = read_safetensors_tensor(shard, wname)
                bias = child.bias.detach().clone() if child.bias is not None else None
                sana = SanaLinear.from_codes(codes, shared, bias=bias).cuda()
                parent = layer
                parts = name.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], sana)
        report(f"layers 0..{li}")

    # tied lm_head
    if id(model.lm_head.weight) in tied:
        codes = tied[id(model.lm_head.weight)]
        model.lm_head = SanaLinear.from_codes(codes, shared).cuda()
        report("lm_head (tied)")
    else:
        print("lm_head weight not tied to a swapped embedding", flush=True)
    print("== DIAG3 DONE ==", flush=True)


if __name__ == "__main__":
    main()
