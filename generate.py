import argparse
import json

import torch

from model import GPTLanguageModel
from tokenizer import BPE

device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=500)
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to JSON config file with hyperparameters",
    )
    args = parser.parse_args()

    tokenizer = BPE.load("whatsapp_bpe.json")

    # Load hyperparameter overrides from config file, if it exists
    config = {}
    try:
        with open(args.config, "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        pass

    # Extract relevant hyperparameters, falling back to defaults
    block_size = config.get("block_size", 256)
    n_embd = config.get("n_embd", 384)
    n_head = config.get("n_head", 6)
    n_layer = config.get("n_layer", 6)
    dropout = config.get("dropout", 0.2)
    temperature = config.get("temperature", 0.8)

    model = GPTLanguageModel(
        len(tokenizer),
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        dropout=dropout,
        temperature=temperature,
    ).to(device)

    state = torch.load("wa_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    context = torch.tensor(
        [tokenizer.encode(args.prompt)], dtype=torch.long, device=device
    )
    out = model.generate(context, max_new_tokens=args.tokens)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
