"""python generate.py models/<name> [--prompt "..."]"""

import argparse
from datetime import datetime

import torch

from config import ModelDir
from model import GPTLanguageModel
from tokenizer import BPE

device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, help="overrides config.json")
    args = parser.parse_args()

    model_dir = ModelDir(args.model_dir)
    cfg = model_dir.load_config()
    if not model_dir.checkpoint.exists():
        raise SystemExit(f"No trained model yet. Run: python train.py {args.model_dir}")

    checkpoint = torch.load(
        model_dir.checkpoint, map_location=device, weights_only=True
    )
    tokenizer = BPE.from_dict(checkpoint["tokenizer"])
    model = GPTLanguageModel(len(tokenizer), **checkpoint["params"]).to(device)
    model.load_state_dict(checkpoint["model"])

    context = torch.tensor(
        [tokenizer.encode(args.prompt or "\n")], dtype=torch.long, device=device
    )
    temperature = args.temperature if args.temperature is not None else cfg.temperature
    out = model.generate(context, args.tokens, temperature)
    text = tokenizer.decode(out[0].tolist())

    model_dir.samples.mkdir(exist_ok=True)
    path = model_dir.samples / f"sample_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
