"""Raw files in <model>/train  ->  tokenizer and token ids in <model>/build."""

import argparse
import hashlib
import json
import random

import torch

from config import ModelDir
from tokenizer import BPE
from whatsapp import format_chat, is_whatsapp


def prepare(model_dir, cfg, tokenizer=None):
    files = sorted(model_dir.train.rglob("*.txt"))
    if not files:
        raise SystemExit(f"Put at least one .txt file into {model_dir.train}")

    digest = hashlib.sha256(
        json.dumps(
            [
                cfg.format,
                cfg.vocab_size,
                cfg.special_tokens,
                cfg.doc_separator,
                tokenizer.to_dict() if tokenizer else None,
            ]
        ).encode()
    )
    for path in files:
        digest.update(path.read_bytes())
    fingerprint = digest.hexdigest()

    built = [model_dir.tokenizer, model_dir.data, model_dir.fingerprint]
    if (
        all(p.exists() for p in built)
        and model_dir.fingerprint.read_text() == fingerprint
    ):
        return

    print(f"Preparing {len(files)} file(s)...")
    texts, specials = [], set(cfg.special_tokens)
    for path in files:
        raw = path.read_text(encoding="utf-8-sig")
        if cfg.format == "whatsapp" or (cfg.format == "auto" and is_whatsapp(raw)):
            text, speakers = format_chat(raw)
            specials |= {f"{name}:" for name in speakers} | {"<|next|>", "<|ende|>"}
        else:
            text = raw
        texts.append(text)

    sep = cfg.doc_separator
    if sep:
        docs = [d.strip() for t in texts for d in t.split(sep) if d.strip()]
        random.Random(42).shuffle(docs)
        text = "".join(f"{d}{sep}\n" for d in docs)
        specials.add(sep)
        print(f"Shuffled {len(docs)} documents")
    else:
        text = "\n".join(texts)

    model_dir.dataset.parent.mkdir(exist_ok=True)
    model_dir.dataset.write_text(text, encoding="utf-8")
    tokenizer = tokenizer or BPE.train(text, cfg.vocab_size, sorted(specials))
    tokenizer.save(model_dir.tokenizer)
    print("Tokenizer train Finished")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.int32)
    torch.save(data, model_dir.data)
    print("Data encoded")
    model_dir.fingerprint.write_text(fingerprint)
    print(f"{len(data)} tokens, vocabulary of {len(tokenizer)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optional: train.py runs this automatically."
    )
    parser.add_argument("model_dir")
    model_dir = ModelDir(parser.parse_args().model_dir)
    prepare(model_dir, model_dir.load_config())
