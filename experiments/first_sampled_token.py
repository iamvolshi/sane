"""First non-steered (sampled) token capture, Darren's ask Dec 9
6:14 AM EST. SANA modules, temperature 0.7, top_p 0.95, fixed
seed recorded. Same four prompts as the parity run plus one open
prompt. Captures first sampled token and full sampled generations
for SANA and reference under the same seed.

Run on box after the corrected parity receipt:
python3 experiments/first_sampled_token.py /root/model
Writes receipts/first-sampled-token.json (never touches
receipts/first-run-20261209-1045Z/).
"""
import datetime
import gc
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
SEED = 20261209
TEMPERATURE = 0.7
TOP_P = 0.95
PROMPTS = [
    "The capital of France is",
    "Water is made of hydrogen and",
    "def fibonacci(n):",
    "The mitochondria is known as the",
    "Tell me something true about the ocean:",
]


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

    def sample_all():
        out = {}
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            gen = torch.Generator(device="cuda").manual_seed(SEED)
            with torch.no_grad():
                gen_ids = model.generate(
                    ids, max_new_tokens=48, do_sample=True,
                    temperature=TEMPERATURE, top_p=TOP_P, generator=gen,
                    pad_token_id=tok.eos_token_id)
            new = gen_ids[0, ids.shape[1]:].cpu().tolist()
            out[p] = {"tokens": new,
                      "text": tok.decode(new, skip_special_tokens=True)}
        return out

    ref = sample_all()

    tied = {}

    def swap(module, prefix=""):
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            wname = full + ".weight"
            if isinstance(child, nn.Linear) and wname not in sm \
                    and id(child.weight) in tied:
                if type(child).forward is nn.Linear.forward:
                    codes = tied[id(child.weight)]
                    bias = child.bias.detach().clone() \
                        if child.bias is not None else None
                    setattr(module, name,
                            SanaLinear.from_codes(codes, shared,
                                                  bias=bias).cuda())
                continue
            if isinstance(child, nn.Linear) and wname in sm:
                if sm[wname][1]["dtype"] != "BF16":
                    continue
                if type(child).forward is not nn.Linear.forward:
                    continue
                codes = read_safetensors_tensor(sm[wname][0], wname)
                bias = child.bias.detach().clone() \
                    if child.bias is not None else None
                setattr(module, name,
                        SanaLinear.from_codes(codes, shared, bias=bias).cuda())
            elif isinstance(child, nn.Embedding) and wname in sm:
                if sm[wname][1]["dtype"] != "BF16":
                    continue
                scale = float(getattr(child, "scalar_embed_scale", 1.0))
                if type(child).forward is not nn.Embedding.forward \
                        and scale == 1.0:
                    continue
                codes = read_safetensors_tensor(sm[wname][0], wname)
                tied[id(child.weight)] = codes
                setattr(module, name,
                        SanaEmbedding.from_codes(codes, shared,
                                                 scale=scale).cuda())
            else:
                swap(child, full + ".")

    swap(model)
    gc.collect()
    torch.cuda.empty_cache()
    sana = sample_all()

    first_prompt = PROMPTS[0]
    first_id = sana[first_prompt]["tokens"][0]
    receipt = {
        "first_sampled_token": {
            "token_id": int(first_id),
            "token_text": tok.decode([first_id]),
            "prompt": first_prompt,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "timestamp_utc": datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            "reference_first_token_id": int(ref[first_prompt]["tokens"][0]),
            "reference_first_token_text": tok.decode(
                [ref[first_prompt]["tokens"][0]]),
        },
        "what": "first non-steered token: SANA native sampling vs reference, matched seed",
        "prompts": PROMPTS,
        "reference": ref,
        "sana": sana,
    }
    out_path = Path("receipts/first-sampled-token.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt["first_sampled_token"], indent=2), flush=True)
    print("== FIRST SAMPLED TOKEN DONE ==", flush=True)


if __name__ == "__main__":
    main()
