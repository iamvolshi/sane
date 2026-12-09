"""Load SANE Nemotron from this package, standalone.
(SANE = State-Addressed Neural Engineering; renamed from
SANA Dec 9, 2026, 11:43 AM EST. Historical receipts keep
the original name.)

Usage:
  SANA_WRAPPER_KEY=<hex> python3 loader.py \
      --model-dir /path/to/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 \
      --prompt "The capital of France is" [--mode hybrid|preload|tile]

Standalone means: the checkpoint directory supplies config and
tokenizer ONLY. No checkpoint weights are loaded. The model
skeleton is built from config, every Linear/Embedding is
seated from package states (states.bin + table.npy), and
every remaining parameter (norms, biases, conv weights) is
materialized dense from the same package states. 60
checkpoint tensors (frozen shared-KV copies, layers 15-34
k/v/k_norm) have no parameter in the architecture and are
correctly not materialized; lm_head is tied to embed_tokens
(receipts/package-fidelity-dec9.json).

Modes: hybrid (default, locked shipping mode: unseals the
road map priority sequence with the wrapper-held key,
pre-derives census-hot sections in recorded touch order,
remaining sections resolve lazily on first use and cache,
then wipes the sequence; no runtime profiling), preload
(resolve every weight at load, measured fallback), tile
(resident-small state decode).

The road map seal key is held by the wrapper, never shipped
in the package: pass --wrapper-key-file or set
SANA_WRAPPER_KEY. The manifest KID + hashes bind integrity
only. Identifier disclosure: the env var name
SANA_WRAPPER_KEY and the seal keystream domain
b"sana-roadmap-seal-v2" retain their pre-rename names from
the tested revision (65ff995) on purpose: renaming either
would diverge this delivery from the revision the fidelity
receipt measured (env var) or force a reseal (domain).
They are tested-revision identifiers retained for lineage,
not current product naming.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG.parent / "sana-repo"))
sys.path.insert(0, str(PKG))
from roadmap_sealed import load_priority_sequence, wipe_priority_sequence
from sana.hybrid_layer import HybridEmbedding, HybridLinear
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable
from sana.torch_layer import _pack_words, _unpack_values


def _decode_dense(packed, shape, table_t):
    n = int(np.prod(shape)) if shape else 1
    words = _pack_words(packed).cuda()
    out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    CH = 1 << 24
    for v0 in range(0, n, CH):
        cnt = min(CH, n - v0)
        ranks = _unpack_values(words, v0, cnt)
        out[v0:v0 + cnt] = table_t[ranks]
        del ranks
    del words
    return out.reshape(shape).contiguous()


def build_model(model_dir, mode="hybrid", wrapper_key=None,
                key_file=None, fused=False, pkg_dir=None):
    """Build the SANE model standalone from package states.
    Returns (model, tokenizer, info dict)."""
    pkg = Path(pkg_dir) if pkg_dir else PKG
    manifest = json.load(open(pkg / "manifest.json"))
    table = np.load(pkg / "table.npy")
    shared = SharedTable(table).to("cuda")
    table_t = shared.bf16
    states = (pkg / "states.bin").read_bytes()
    by_name = {t["name"]: t for t in manifest["tensors"]}

    def packed_for(name):
        t = by_name[name]
        return states[t["offset"]:t["offset"] + t["bytes"]], t["shape"]

    config = AutoConfig.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16,
        attn_implementation="eager")
    tok = AutoTokenizer.from_pretrained(model_dir)
    embed_words = {}
    seated = set()

    def swap(module, prefix=""):
        for cname, child in list(module.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            is_embedding = isinstance(child, torch.nn.Embedding) or (
                "Embedding" in type(child).__name__
                and isinstance(getattr(child, "weight", None),
                               torch.nn.Parameter)
                and child.weight.ndim == 2)
            if is_embedding:
                packed, shape = packed_for(full + ".weight")
                scale = float(getattr(child, "scalar_embed_scale", 1.0))
                emb = SanaEmbedding(packed, shared, shape[0],
                                    int(np.prod(shape[1:])), scale=scale).cuda()
                embed_words[full] = (emb.words, shape)
                seated.add(full + ".weight")
                setattr(module, cname, emb)
            elif isinstance(child, torch.nn.Linear):
                if full + ".weight" in by_name:
                    packed, shape = packed_for(full + ".weight")
                    bias = None
                    if full + ".bias" in by_name:
                        bp, bs = packed_for(full + ".bias")
                        bias = _decode_dense(bp, bs, table_t)
                        seated.add(full + ".bias")
                    lin = SanaLinear(packed, shared, shape[0],
                                     int(np.prod(shape[1:])), bias=bias).cuda()
                    seated.add(full + ".weight")
                    setattr(module, cname, lin)
                elif full == "lm_head":
                    words, shape = embed_words[
                        "model.language_model.embed_tokens"]
                    setattr(module, cname, SanaLinear.from_shared_words(
                        words, shared, shape[0], int(np.prod(shape[1:])),
                        bias=None))
            else:
                swap(child, full)

    swap(model)
    SanaLinear.compute_fused = fused

    # Materialize every remaining parameter (norms, biases,
    # conv weights) dense from package states. Parameters
    # already seated as SANE modules are skipped; the 60
    # frozen shared-KV checkpoint tensors have no parameter
    # and are not materialized (architecture, not loss).
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    dense_loaded, skipped_no_param = 0, []
    sd = {}
    for name, t in by_name.items():
        if name in seated:
            continue
        if name in params or name in buffers:
            packed, shape = packed_for(name)
            sd[name] = _decode_dense(packed, shape, table_t)
            dense_loaded += 1
        else:
            skipped_no_param.append(name)
    missing, unexpected = model.load_state_dict(sd, strict=False,
                                                assign=True)
    del sd
    torch.cuda.empty_cache()
    # No tie_weights(): lm_head was seated in swap() from the
    # embed_tokens state words (tied architecture), and
    # SanaEmbedding exposes no .weight parameter for HF's
    # tie machinery to bind.
    model = model.cuda().eval()

    info = {"seated_sana_tensors": len(seated),
            "dense_materialized": dense_loaded,
            "skipped_no_param": len(skipped_no_param),
            "missing_after_load": list(missing),
            "unexpected_after_load": list(unexpected)}

    if mode in ("hybrid", "preload"):
        hybrids = {}

        def wrap(module, prefix=""):
            for cname, child in list(module.named_children()):
                full = f"{prefix}.{cname}" if prefix else cname
                if isinstance(child, SanaEmbedding):
                    setattr(module, cname, HybridEmbedding(child, shared))
                elif isinstance(child, SanaLinear):
                    h = HybridLinear(child)
                    hybrids[full] = h
                    setattr(module, cname, h)
                else:
                    wrap(child, full)

        wrap(model)
        seq = None
        if mode == "preload":
            for h in hybrids.values():
                h.resolve()
        else:
            seq = load_priority_sequence(manifest,
                                         wrapper_key=wrapper_key,
                                         key_file=key_file)
            for name in seq.names:
                if name in hybrids:
                    hybrids[name].resolve()
        # Mission Impossible wipe: derivation complete, scrub
        # the priority sequence payload from memory.
        def rss_bytes():
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
            return None

        mem_before = rss_bytes()
        reach_before = seq.reachable_bytes() if seq else 0
        wipe_priority_sequence(seq)
        reach_after = seq.reachable_bytes() if seq else 0
        del seq
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        mem_after = rss_bytes()
        info["wipe"] = {"rss_before": mem_before,
                        "rss_after": mem_after,
                        "reachable_before": reach_before,
                        "reachable_after": reach_after}
        print(f"roadmap wipe: rss_before={mem_before} "
              f"rss_after={mem_after} reachable "
              f"{reach_before}->{reach_after}")
    return model, tok, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True,
                    help="checkpoint dir (config + tokenizer only; "
                         "weights are never loaded)")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--mode", choices=["hybrid", "preload", "tile"],
                    default="hybrid")
    ap.add_argument("--wrapper-key-file", default=None,
                    help="file holding the wrapper road map key (hex); "
                         "or set SANA_WRAPPER_KEY")
    ap.add_argument("--fused", action="store_true",
                    help="experimental fused Triton matmul (unmeasured)")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args()

    model, tok, info = build_model(
        args.model_dir, mode=args.mode, key_file=args.wrapper_key_file,
        fused=args.fused)
    print(json.dumps(info))
    inputs = tok(args.prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                             do_sample=False, pad_token_id=tok.eos_token_id)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
