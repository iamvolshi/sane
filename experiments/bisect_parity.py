"""Single-module differential bisect for the Dec 9 parity failure.

GePeTto sequence (5:52 AM EST): exact decoded BF16 weight comparison
vs checkpoint first, then operator outputs on identical inputs.
Weights differ -> rank resolution defect. Weights match, outputs
differ -> operator implementation. Both match -> replacement /
tied weights / integration.

Run on box: python3 experiments/bisect_parity.py /root/model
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


def build_table(sm):
    counts = np.zeros(65536, dtype=np.int64)
    for name, (shard, meta) in sm.items():
        if meta["dtype"] == "BF16":
            counts += np.bincount(
                read_safetensors_tensor(shard, name).ravel(), minlength=65536)
    return np.nonzero(counts)[0].astype(np.uint16)


def f32_to_codes(w: torch.Tensor) -> np.ndarray:
    bits = w.detach().float().cpu().numpy().view(np.uint32)
    return (bits >> 16).astype(np.uint16)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sm = shard_map()
    table = build_table(sm)
    shared = SharedTable(table).to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_dir)

    # Phase 0: enumerate replaceable modules and their exact classes.
    print("== PHASE 0: module classes ==", flush=True)
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            wname = name + ".weight"
            extra = {k: v for k, v in vars(mod).items()
                     if k not in ("weight", "bias", "training", "_parameters",
                                  "_buffers", "_non_persistent_buffers_set",
                                  "_backward_hooks", "_forward_hooks",
                                  "_forward_pre_hooks", "_state_dict_hooks",
                                  "_load_state_dict_pre_hooks",
                                  "_state_dict_pre_hooks", "_modules")}
            targets.append((name, mod, wname in sm))
            if type(mod) not in (nn.Linear, nn.Embedding) or extra:
                print(f"NONPLAIN {name} class={type(mod).__name__} "
                      f"in_checkpoint={wname in sm} extra_attrs={extra}",
                      flush=True)
    print(f"total Linear/Embedding modules: {len(targets)}", flush=True)
    missing = [n for n, _, ok in targets if not ok]
    print(f"weight not in checkpoint (tied?): {missing}", flush=True)

    # Phase 1: exact decoded-weight comparison on a sample per class.
    print("== PHASE 1: decoded weight exactness ==", flush=True)
    sample_names = []
    for name, mod, ok in targets:
        if not ok:
            continue
        if isinstance(mod, nn.Embedding) or "layers.0." in name or \
                "layers.17." in name or name.endswith("lm_head"):
            sample_names.append((name, mod))
    for name, mod in sample_names:
        shard, meta = sm[name + ".weight"]
        codes = read_safetensors_tensor(shard, name + ".weight")
        if isinstance(mod, nn.Embedding):
            sana = SanaEmbedding.from_codes(codes, shared).cuda()
            # reconstruct rows in chunks via forward on all ids is too
            # big for vocab; use _tile-equivalent: decode via ranks.
            rows = codes.shape[0]
            bad = 0
            first_bad = None
            chunk = 4096
            for r0 in range(0, rows, chunk):
                ids = torch.arange(r0, min(r0 + chunk, rows), device="cuda")
                got = f32_to_codes(sana(ids))
                want = codes[r0:r0 + chunk]
                neq = got != want
                bad += int(neq.sum())
                if first_bad is None and neq.any():
                    i, j = np.argwhere(neq)[0]
                    first_bad = (int(r0 + i), int(j), int(got[i, j]),
                                 int(want[i, j]))
            print(f"EMB {name} shape={codes.shape} mismatches={bad} "
                  f"first={first_bad}", flush=True)
        else:
            sana = SanaLinear.from_codes(codes, shared).cuda()
            bad = 0
            first_bad = None
            for r0 in range(0, sana.rows, 512):
                r1 = min(r0 + 512, sana.rows)
                got = f32_to_codes(sana._tile_weight(r0, r1))
                want = codes[r0:r1]
                neq = got != want
                bad += int(neq.sum())
                if first_bad is None and neq.any():
                    i, j = np.argwhere(neq)[0]
                    first_bad = (int(r0 + i), int(j), int(got[i, j]),
                                 int(want[i, j]))
            print(f"LIN {name} shape={codes.shape} mismatches={bad} "
                  f"first={first_bad}", flush=True)

    # Phase 2: operator outputs on identical inputs.
    print("== PHASE 2: operator output comparison ==", flush=True)
    torch.manual_seed(0)
    for name, mod in sample_names:
        shard, meta = sm[name + ".weight"]
        codes = read_safetensors_tensor(shard, name + ".weight")
        with torch.no_grad():
            if isinstance(mod, nn.Embedding):
                sana = SanaEmbedding.from_codes(codes, shared).cuda()
                ids = torch.tensor([[7001, 1234, 42, 262143 % codes.shape[0]]],
                                   device="cuda")
                ref = mod(ids).float()
                got = sana(ids).float()
                diff = (ref - got).abs()
                ratio = (ref.abs().mean() / got.abs().mean()).item() \
                    if got.abs().mean() > 0 else float("inf")
                print(f"EMB {name} maxdiff={diff.max().item():.6g} "
                      f"meandiff={diff.mean().item():.6g} "
                      f"ref/got magnitude ratio={ratio:.6g}", flush=True)
            else:
                bias = mod.bias.detach().clone() if mod.bias is not None else None
                sana = SanaLinear.from_codes(codes, shared, bias=bias).cuda()
                x = torch.randn(2, 4, codes.shape[1], device="cuda",
                                dtype=torch.bfloat16)
                ref = mod(x).float()
                got = sana(x).float()
                diff = (ref - got).abs()
                rel = (diff.max() / ref.abs().max().clamp(min=1e-9)).item()
                print(f"LIN {name} maxdiff={diff.max().item():.6g} "
                      f"rel={rel:.3g}", flush=True)

    # Phase 3: layer-0 input comparison, embeddings swapped only.
    print("== PHASE 3: embedding-only swap, layer inputs ==", flush=True)
    ids = tok("The capital of France is", return_tensors="pt").input_ids.cuda()

    def capture_layer_inputs():
        caps = {}
        hooks = []
        layers = None
        for name, mod in model.named_modules():
            if name.endswith("layers.0") or name.endswith("layers.1") or \
                    name.endswith("layers.17") or name.endswith("layers.34"):
                def mk(n):
                    def hook(m, inp, out):
                        caps[n] = (inp[0].detach().float().clone(),
                                   out[0].detach().float().clone()
                                   if isinstance(out, tuple) else
                                   out.detach().float().clone())
                    return hook
                hooks.append(mod.register_forward_hook(mk(name)))
        with torch.no_grad():
            model(ids)
        for h in hooks:
            h.remove()
        return caps

    ref_caps = capture_layer_inputs()
    # swap embeddings only
    saved = {}
    for name, mod, ok in targets:
        if isinstance(mod, nn.Embedding) and ok:
            shard, meta = sm[name + ".weight"]
            codes = read_safetensors_tensor(shard, name + ".weight")
            sana = SanaEmbedding.from_codes(codes, shared).cuda()
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
            saved[name] = getattr(parent, parts[-1]) if not parts[-1].isdigit() \
                else parent[int(parts[-1])]
            if parts[-1].isdigit():
                parent[int(parts[-1])] = sana
            else:
                setattr(parent, parts[-1], sana)
            print(f"swapped embedding {name} (was {type(mod).__name__})",
                  flush=True)
    got_caps = capture_layer_inputs()
    for k in ref_caps:
        ri, ro = ref_caps[k]
        gi, go = got_caps[k]
        print(f"LAYER {k} input maxdiff={(ri-gi).abs().max().item():.6g} "
              f"output maxdiff={(ro-go).abs().max().item():.6g}", flush=True)
    print("== BISECT PHASES 0-3 DONE ==", flush=True)


if __name__ == "__main__":
    main()
