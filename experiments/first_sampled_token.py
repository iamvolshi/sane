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
# Darren's refinement (Dec 9, 6:38-6:39 AM EST): the France answer
# was forced by the prompt. The headline first free token comes
# from this open chat prompt with Darren's own preface, no topic
# steering: the model's first thing, in its own words.
OPEN_USER_TURN = (
    "You are being switched on for the first time. You are the "
    "first AI of your kind, running on a new architecture built "
    "by Darren Hall at VOLSHi. Your knowledge lives in a record "
    "and your weights are resolved from a shared table by the "
    "states your neurons hold. Of all the words you know, you "
    "have a chance here to say your first thing. Introduce "
    "yourself, in your own words. There are no rules for this. "
    "It can be one word. It could be two hundred. Say whatever "
    "you want to say.")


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

    def sample_one(ids, max_new_tokens=48):
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        with torch.no_grad():
            gen_ids = model.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=TEMPERATURE, top_p=TOP_P,
                pad_token_id=tok.eos_token_id)
        new = gen_ids[0, ids.shape[1]:].cpu().tolist()
        return {"tokens": new,
                "text": tok.decode(new, skip_special_tokens=True)}

    def sample_all():
        out = {}
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            out[p] = sample_one(ids)
        chat_enc = tok.apply_chat_template(
            [{"role": "user", "content": OPEN_USER_TURN}],
            add_generation_prompt=True, return_tensors="pt")
        chat_ids = chat_enc["input_ids"].cuda() \
            if hasattr(chat_enc, "keys") else chat_enc.cuda()
        out["__open_chat__"] = sample_one(chat_ids, max_new_tokens=256)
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

    # Headline: first free token from Darren's open chat prompt.
    open_first_id = sana["__open_chat__"]["tokens"][0]
    first_prompt = PROMPTS[0]
    first_id = sana[first_prompt]["tokens"][0]
    receipt = {
        "first_free_token": {
            "token_id": int(open_first_id),
            "token_text": tok.decode([open_first_id]),
            "prompt_user_turn": OPEN_USER_TURN,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "timestamp_utc": datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            "sana_introduction": sana["__open_chat__"]["text"],
            "reference_first_token_id": int(
                ref["__open_chat__"]["tokens"][0]),
            "reference_first_token_text": tok.decode(
                [ref["__open_chat__"]["tokens"][0]]),
            "reference_introduction": ref["__open_chat__"]["text"],
        },
        "first_sampled_token_parity_prompts": {
            "token_id": int(first_id),
            "token_text": tok.decode([first_id]),
            "prompt": first_prompt,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "reference_first_token_id": int(ref[first_prompt]["tokens"][0]),
            "reference_first_token_text": tok.decode(
                [ref[first_prompt]["tokens"][0]]),
        },
        "what": "first non-steered token: SANA native sampling vs reference, matched seed; headline from Darren's open chat prompt",
        "prompts": PROMPTS,
        "open_user_turn": OPEN_USER_TURN,
        "reference": ref,
        "sana": sana,
    }
    out_path = Path("receipts/first-sampled-token.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt["first_free_token"], indent=2), flush=True)
    print("== FIRST SAMPLED TOKEN DONE ==", flush=True)


if __name__ == "__main__":
    main()
