"""Diag2: embedding operator differential (Dec 9 parity failure).

Phase 0/1 evidence: decoded weights exact everywhere sampled;
embed_tokens and embed_tokens_per_layer are
Gemma4TextScaledWordEmbedding with scalar_embed_scale 39.1918...
and 16.0. This script confirms the operator divergence and names
the first diverging module: original embedding vs SanaEmbedding
on identical ids, then layer inputs with embeddings swapped only.

Run on box: python3 experiments/diag2_embeddings.py /root/model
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
from sana.torch_layer import SanaEmbedding, SharedTable

model_dir = Path(sys.argv[1])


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

    embs = [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Embedding)]
    print(f"embeddings: {[n for n, _ in embs]}", flush=True)

    # Operator comparison on identical ids.
    for name, mod in embs:
        shard, meta = sm[name + ".weight"]
        codes = read_safetensors_tensor(shard, name + ".weight")
        scale = getattr(mod, "scalar_embed_scale", None)
        # Sampled weight exactness for the big per-layer table:
        # build Sana from a row slice to avoid the 2.35B CPU pack.
        if codes.shape[0] * codes.shape[1] > 50_000_000:
            sub = codes[:8192]
            sana_sub = SanaEmbedding.from_codes(sub, shared).cuda()
            ids = torch.arange(8192, device="cuda")
            with torch.no_grad():
                got = sana_sub(ids)
            got_codes = (got.float().cpu().numpy().view(np.uint32) >> 16) \
                .astype(np.uint16)
            bad = int((got_codes != sub).sum())
            print(f"EMB {name} sampled rows 0..8191 mismatches={bad}",
                  flush=True)
            # operator compare on the same slice rows
            ids2 = torch.tensor([[7001, 1234, 42, 8191]], device="cuda")
            with torch.no_grad():
                ref = mod(ids2).float()
                got2 = sana_sub(ids2).float()
            diff = (ref - got2).abs()
            ratio = (ref.abs().mean() / got2.abs().mean()).item()
            print(f"EMB {name} class={type(mod).__name__} scale={scale} "
                  f"maxdiff={diff.max().item():.6g} "
                  f"ref/got ratio={ratio:.6g}", flush=True)
            del sana_sub
            torch.cuda.empty_cache()
        else:
            sana = SanaEmbedding.from_codes(codes, shared).cuda()
            ids = torch.tensor([[7001, 1234, 42, 262143]], device="cuda")
            with torch.no_grad():
                ref = mod(ids).float()
                got = sana(ids).float()
            diff = (ref - got).abs()
            ratio = (ref.abs().mean() / got.abs().mean()).item()
            print(f"EMB {name} class={type(mod).__name__} scale={scale} "
                  f"maxdiff={diff.max().item():.6g} "
                  f"ref/got ratio={ratio:.6g}", flush=True)
            # scaled reconstruction check: does got*scale == ref?
            if scale is not None:
                d2 = (ref - got * float(scale)).abs()
                print(f"EMB {name} after scale multiply: "
                      f"maxdiff={d2.max().item():.6g}", flush=True)

    # Layer inputs with embeddings swapped only (embed_tokens full;
    # per-layer swap skipped here if too big to pack quickly, the
    # operator ratio above already names it).
    ids = tok("The capital of France is", return_tensors="pt").input_ids.cuda()

    def capture():
        caps = {}
        hooks = []
        for name, mod in model.named_modules():
            if name.endswith(("layers.0", "layers.1", "layers.17",
                              "layers.34")):
                def mk(n):
                    def hook(m, inp, out):
                        caps[n] = (inp[0].detach().float().clone(),
                                   out[0].detach().float().clone()
                                   if isinstance(out, tuple) else
                                   out.detach().float().clone())
                    return hook
                hooks.append(mod.register_forward_hook(mk(name)))
        with torch.no_grad():
            out = model(ids)
        for h in hooks:
            h.remove()
        return caps, out.logits[0, -1].float().clone()

    ref_caps, ref_logits = capture()
    # swap embed_tokens only
    lm = model.model.language_model
    shard, meta = sm["model.language_model.embed_tokens.weight"]
    codes = read_safetensors_tensor(shard, "model.language_model.embed_tokens.weight")
    orig = lm.embed_tokens
    lm.embed_tokens = SanaEmbedding.from_codes(codes, shared).cuda()
    got_caps, got_logits = capture()
    for k in ref_caps:
        ri, ro = ref_caps[k]
        gi, go = got_caps[k]
        print(f"LAYER {k} input maxdiff={(ri-gi).abs().max().item():.6g} "
              f"output maxdiff={(ro-go).abs().max().item():.6g}", flush=True)
    d = (ref_logits - got_logits).abs()
    print(f"LOGITS embed_tokens-only swap: maxdiff={d.max().item():.6g} "
          f"top1 ref={int(ref_logits.argmax())} got={int(got_logits.argmax())}",
          flush=True)
    lm.embed_tokens = orig
    print("== DIAG2 DONE ==", flush=True)


if __name__ == "__main__":
    main()
