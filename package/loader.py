"""Load SANA Nemotron from this package.

Usage:
  python3 loader.py --model-dir /path/to/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 \
      --prompt "The capital of France is" [--mode hybrid|preload|tile]

Modes: hybrid (default, locked shipping mode: reads the road
map record entry minted at translation time, pre-derives in
recorded touch order, remaining sections resolve lazily on
first use and cache; no runtime profiling), preload (resolve
every weight at load, measured fallback), tile
(resident-small state decode).

The package holds the SANA state representation (states.bin +
table.npy + manifest.json). The Hugging Face checkpoint
directory supplies the model skeleton (config, tokenizer,
norms/biases are also in states.bin; the loader seats every
Linear/Embedding from package states and leaves norm/bias
parameters from the checkpoint load, which Gate A proved
bit-identical to the packed states).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG.parent / "sana-repo"))
from roadmap_sealed import load_priority_sequence, wipe_priority_sequence
from sana.hybrid_layer import HybridEmbedding, HybridLinear
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--mode", choices=["hybrid", "preload", "tile"],
                    default="hybrid",
                    help="hybrid: census road map pre-derive + lazy cache "
                         "(shipping default); preload: resolve all at load; "
                         "tile: resident-small state decode")
    ap.add_argument("--fused", action="store_true",
                    help="experimental: fused Triton state-resolution matmul (unmeasured follow-on)")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args()

    manifest = json.load(open(PKG / "manifest.json"))
    table = np.load(PKG / "table.npy")
    shared = SharedTable(table).to("cuda")
    states = (PKG / "states.bin").read_bytes()
    by_name = {t["name"]: t for t in manifest["tensors"]}

    def packed_for(name):
        t = by_name[name]
        return states[t["offset"]:t["offset"] + t["bytes"]], t["shape"]

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    embed_words = {}

    def swap(module, prefix=""):
        for cname, child in list(module.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, torch.nn.Embedding):
                packed, shape = packed_for(full + ".weight")
                scale = float(getattr(child, "scalar_embed_scale", 1.0))
                emb = SanaEmbedding(packed, shared, shape[0],
                                    int(np.prod(shape[1:])), scale=scale).cuda()
                embed_words[full] = (emb.words, shape)
                setattr(module, cname, emb)
            elif isinstance(child, torch.nn.Linear):
                bias = child.bias.detach() if child.bias is not None else None
                if full + ".weight" in by_name:
                    packed, shape = packed_for(full + ".weight")
                    lin = SanaLinear(packed, shared, shape[0],
                                     int(np.prod(shape[1:])), bias=bias).cuda()
                    setattr(module, cname, lin)
                elif full == "lm_head":
                    words, shape = embed_words[
                        "model.language_model.embed_tokens"]
                    setattr(module, cname, SanaLinear.from_shared_words(
                        words, shared, shape[0], int(np.prod(shape[1:])),
                        bias=bias))
            else:
                swap(child, full)

    swap(model)
    SanaLinear.compute_fused = args.fused

    if args.mode in ("hybrid", "preload"):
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
        if args.mode == "preload":
            for h in hybrids.values():
                h.resolve()
        else:
            # KID-bound sealed priority sequence; no readable
            # census bytes ship with the package.
            seq = load_priority_sequence(manifest)
            for name in seq:
                if name in hybrids:
                    hybrids[name].resolve()
        # Mission Impossible wipe: derivation complete, wipe the
        # priority sequence / census data from memory.
        def rss_bytes():
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
            return None

        mem_before = rss_bytes()
        wipe_priority_sequence(seq)
        del seq
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mem_after = rss_bytes()
        print(f"roadmap wipe: rss_before={mem_before} "
              f"rss_after={mem_after}")
    inputs = tok(args.prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                             do_sample=False, pad_token_id=tok.eos_token_id)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
