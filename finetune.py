"""python finetune.py models/<new> models/<base>"""

import argparse
import json
from dataclasses import asdict, replace

import torch

from config import ModelDir
from prepare import prepare
from tokenizer import BPE
from train import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", help="new folder containing train/*.txt")
    parser.add_argument("base_dir", help="trained model to start from")
    args = parser.parse_args()

    model_dir, base_dir = ModelDir(args.model_dir), ModelDir(args.base_dir)
    if model_dir.root.resolve() == base_dir.root.resolve():
        raise SystemExit("The new model needs its own folder.")
    if not base_dir.checkpoint.exists():
        raise SystemExit(f"{base_dir.root} has no trained model yet.")
    if model_dir.checkpoint.exists() and not model_dir.base.exists():
        raise SystemExit(f"{model_dir.root} already holds a normally trained model.")

    # first run: copy the base config, with gentler training
    if not model_dir.config_file.exists():
        base_cfg = base_dir.load_config()
        cfg = replace(
            base_cfg,
            learning_rate=base_cfg.learning_rate / 10,
            max_iters=max(1, base_cfg.max_iters // 5),
        )
        model_dir.config_file.write_text(
            json.dumps(asdict(cfg), indent=4), encoding="utf-8"
        )
    cfg = model_dir.load_config()

    checkpoint = torch.load(base_dir.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = BPE.from_dict(checkpoint["tokenizer"])
    params = {**checkpoint["params"], "dropout": cfg.dropout}
    cfg = replace(cfg, block_size=params["block_size"])

    prepare(model_dir, cfg, tokenizer)
    data = torch.load(model_dir.data, weights_only=True)
    unknown = (data == tokenizer.vocab["<unk>"]).float().mean().item()
    if unknown:
        print(
            f"Warning: {unknown:.1%} of the new tokens are unknown to the base tokenizer."
        )

    model_dir.base.write_text(base_dir.root.as_posix(), encoding="utf-8")
    fit(model_dir, cfg, params, tokenizer, checkpoint["model"])


if __name__ == "__main__":
    main()
