"""Decode time-split profile (Dec 9, GePeTto 8:12): Python
dispatch/kernel launches vs state decode + table lookup vs
temp allocation/transfer vs matmul. Seats SANA (tied words
shared), profiles 30 decode steps with torch.profiler and
manual segment timing inside SanaLinear.forward.
Receipt: receipts/profile-decode-dec9.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable

MODEL_DIR = Path(sys.argv[1])

SEG = {"decode_lookup": 0.0, "matmul": 0.0, "calls": 0}
_orig_tile = SanaLinear._tile_weight


def timed_tile(self, r0, r1):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    w = _orig_tile(self, r0, r1)
    torch.cuda.synchronize()
    SEG["decode_lookup"] += time.perf_counter() - t0
    return w


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    import struct
    shard_map = {}
    counts = np.zeros(65536, dtype=np.int64)
    for shard in sorted(MODEL_DIR.glob("*.safetensors")):
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name in header:
            if name != "__metadata__":
                shard_map[name] = shard
    for name, shard in shard_map.items():
        counts += np.bincount(read_safetensors_tensor(shard, name).ravel(),
                              minlength=65536)
    shared = SharedTable(np.nonzero(counts)[0].astype(np.uint16)).to("cuda")
    embed_words = {}

    def swap(module, prefix=""):
        for cname, child in list(module.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, torch.nn.Embedding):
                codes = read_safetensors_tensor(shard_map[full + ".weight"],
                                                full + ".weight")
                scale = float(getattr(child, "scalar_embed_scale", 1.0))
                emb = SanaEmbedding.from_codes(codes, shared,
                                               scale=scale).cuda()
                embed_words[full] = (emb.words, codes.shape)
                setattr(module, cname, emb)
            elif isinstance(child, torch.nn.Linear):
                bias = child.bias.detach() if child.bias is not None else None
                if full + ".weight" in shard_map:
                    codes = read_safetensors_tensor(
                        shard_map[full + ".weight"], full + ".weight")
                    setattr(module, cname, SanaLinear.from_codes(
                        codes, shared, bias=bias).cuda())
                elif full == "lm_head":
                    words, shape = embed_words[
                        "model.language_model.embed_tokens"]
                    setattr(module, cname, SanaLinear.from_shared_words(
                        words, shared, shape[0], shape[1], bias=bias))
            else:
                swap(child, full)

    swap(model)
    inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=16, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    SanaLinear._tile_weight = timed_tile
    SEG["decode_lookup"] = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=33, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    decode_time = SEG["decode_lookup"]
    SanaLinear._tile_weight = _orig_tile
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=21, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    events = prof.key_averages()
    top = []
    for e in sorted(events, key=lambda x: -x.self_device_time_total)[:15]:
        top.append({"op": e.key, "count": e.count,
                    "self_cuda_us": e.self_device_time_total,
                    "self_cpu_us": e.self_cpu_time_total})
    receipt = {
        "what": "decode time split, 32 decode steps after prefill",
        "wall_s_32_steps": wall,
        "decode_lookup_s_synchronized": decode_time,
        "decode_lookup_share_of_wall": decode_time / wall,
        "note": "synchronized segment timing serializes launches, "
                "so decode_lookup share is an upper bound on "
                "decode+lookup and wall includes dispatch gaps; "
                "profiler top ops give launch counts",
        "top_ops_by_cuda": top,
    }
    with open("receipts/profile-decode-dec9.json", "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"wall={wall:.2f}s decode_lookup={decode_time:.2f}s "
          f"share={decode_time / wall:.3f}", flush=True)
    for t in top[:8]:
        print(t["op"], t["count"], f"{t['self_cuda_us'] / 1000:.1f}ms",
              flush=True)
    print("== PROFILE DONE ==", flush=True)


if __name__ == "__main__":
    main()
