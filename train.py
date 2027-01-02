"""python train.py models/<name>"""

import argparse
from datetime import datetime

import torch

from config import ModelDir
from model import GPTLanguageModel
from prepare import prepare
from tokenizer import BPE

device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data, cfg):
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.long().to(device), y.long().to(device)


@torch.no_grad()
@torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
def estimate_loss(model, splits, cfg):
    model.eval()
    out = {
        name: sum(model(*get_batch(data, cfg))[1].item() for _ in range(cfg.eval_iters))
        / cfg.eval_iters
        for name, data in splits.items()
    }
    model.train()
    return out


def fit(model_dir, cfg, params, tokenizer, weights=None):
    torch.manual_seed(1337)
    data = torch.load(model_dir.data, weights_only=True)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}
    if min(len(s) for s in splits.values()) <= cfg.block_size:
        raise SystemExit("Not enough data: add more text.")

    model = GPTLanguageModel(len(tokenizer), **params).to(device)
    if weights:
        model.load_state_dict(weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    model_dir.checkpoint.parent.mkdir(exist_ok=True)
    model_dir.logs.mkdir(exist_ok=True)
    log_file = model_dir.logs / f"train_{datetime.now():%Y%m%d_%H%M%S}.log"

    def log(message):
        print(message)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    log(
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {device}"
    )
    best = float("inf")
    for step in range(cfg.max_iters):
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            losses = estimate_loss(model, splits, cfg)
            log(
                f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
            )
            if losses["val"] < best:
                best = losses["val"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "params": params,
                        "tokenizer": tokenizer.to_dict(),
                    },
                    model_dir.checkpoint,
                )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(*get_batch(splits["train"], cfg))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    model_dir = ModelDir(parser.parse_args().model_dir)
    if model_dir.base.exists():
        base = model_dir.base.read_text(encoding="utf-8")
        raise SystemExit(
            f"This is a finetuned model. Run: python finetune.py {model_dir.root} {base}"
        )
    cfg = model_dir.load_config()
    prepare(model_dir, cfg)
    params = {
        k: getattr(cfg, k)
        for k in ("block_size", "n_embd", "n_head", "n_layer", "dropout")
    }
    fit(model_dir, cfg, params, BPE.load(model_dir.tokenizer))


if __name__ == "__main__":
    main()
