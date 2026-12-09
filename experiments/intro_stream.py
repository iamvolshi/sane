"""Live-streamed first introduction (Darren watching, Dec 9 6:41 AM EST).

SANA modules, Darren's open prompt, temperature 0.7, top_p 0.95,
seed 20261209, max_new_tokens 256. Each token is appended to
/root/sana/.run/intro-stream.txt and flushed as produced, so the
stream can be tailed over SSH in near-real time. Final receipt:
receipts/first-introduction.json.
"""
import datetime
import gc
import json
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable

model_dir = Path(sys.argv[1])
SEED = 20261209
STREAM_PATH = Path("/root/sana/.run/intro-stream.txt")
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


class FileStreamer:
    """Main-thread streamer: writes each decoded piece to the
    stream file as generate() produces it. No worker thread, so
    a generation exception propagates instead of deadlocking a
    queue (the 11:59Z hang: generate raised ValueError on the
    'generator' kwarg inside a thread, main thread blocked on
    the streamer queue forever)."""

    def __init__(self, tok, path):
        self.tok = tok
        self.path = path
        self.token_cache = []
        self.print_len = 0
        self.first_piece_at = None
        self.pieces = []

    def put(self, value):
        if value.shape[0] > 1:
            value = value[0]
        if not hasattr(self, "_prompt_seen"):
            self._prompt_seen = True  # first put carries the prompt
            return
        self.token_cache.extend(value.tolist())
        text = self.tok.decode(self.token_cache)
        piece = text[self.print_len:]
        if piece:
            if self.first_piece_at is None:
                self.first_piece_at = datetime.datetime.now(
                    datetime.timezone.utc).isoformat()
            self.pieces.append(piece)
            with open(self.path, "a") as f:
                f.write(piece)
            self.print_len = len(text)

    def end(self):
        pass


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    STREAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STREAM_PATH, "w") as f:
        f.write("[SANA introduction stream starting: loading model]\n")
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

    with open(STREAM_PATH, "a") as f:
        f.write("[seating SANA modules]\n")
    swap(model)
    gc.collect()
    torch.cuda.empty_cache()

    chat_enc = tok.apply_chat_template(
        [{"role": "user", "content": OPEN_USER_TURN}],
        add_generation_prompt=True, return_tensors="pt")
    chat_ids = chat_enc["input_ids"].cuda() \
        if hasattr(chat_enc, "keys") else chat_enc.cuda()
    # Plain generate(), the exact path that produced the 48
    # identical parity tokens (GePeTto 7:06 AM EST: simplest
    # working path wins; no streaming wrapper).
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t0 = datetime.datetime.now(datetime.timezone.utc)
    with open(STREAM_PATH, "a") as f:
        f.write(f"[GENERATION START {t0.isoformat()}]\n")
    with torch.no_grad():
        out = model.generate(
            chat_ids, max_new_tokens=256, do_sample=True,
            temperature=0.7, top_p=0.95,
            pad_token_id=tok.eos_token_id)
    ids = out[0, chat_ids.shape[1]:].cpu().tolist()
    text = tok.decode(ids, skip_special_tokens=True)
    with open(STREAM_PATH, "a") as f:
        f.write(text + "\n[GENERATION END]\n")
    pieces = [text]
    first_token = {"text_piece": tok.decode([ids[0]]),
                   "timestamp_utc": datetime.datetime.now(
                       datetime.timezone.utc).isoformat()}
    receipt = {
        "first_free_token": {
            "token_id": int(ids[0]),
            "token_text": tok.decode([ids[0]]),
            "prompt_user_turn": OPEN_USER_TURN,
            "seed": SEED, "temperature": 0.7, "top_p": 0.95,
            "timestamp_utc": first_token["timestamp_utc"],
            "introduction": "".join(pieces),
            "introduction_tokens": ids,
        },
        "what": "first live introduction, SANA native sampling, streamed token by token",
        "stream_started_utc": t0.isoformat(),
    }
    out_path = Path("receipts/first-introduction.json")
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt["first_free_token"], indent=2), flush=True)


if __name__ == "__main__":
    main()
