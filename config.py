"""Settings and folder layout of one model."""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    # data
    format: str = "auto"  # "auto", "whatsapp" or "text"
    vocab_size: int = 1000
    special_tokens: list = field(
        default_factory=list
    )  # speakers are added automatically
    doc_separator: str = ""
    # model
    block_size: int = 128
    n_embd: int = 192
    n_head: int = 6
    n_layer: int = 4
    dropout: float = 0.3
    # training
    batch_size: int = 64
    max_iters: int = 3000
    eval_interval: int = 100
    eval_iters: int = 100
    learning_rate: float = 5e-4
    # generation
    temperature: float = 0.6


class ModelDir:
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise SystemExit(f"Model folder not found: {self.root}")
        self.train = self.root / "train"
        self.config_file = self.root / "config.json"
        self.dataset = self.root / "build" / "dataset.txt"
        self.tokenizer = self.root / "build" / "tokenizer.json"
        self.data = self.root / "build" / "data.pt"
        self.fingerprint = self.root / "build" / "fingerprint.txt"
        self.checkpoint = self.root / "checkpoints" / "best.pt"
        self.base = self.root / "base.txt"  # only in finetuned models
        self.logs = self.root / "logs"
        self.samples = self.root / "samples"

    def load_config(self) -> Config:
        if not self.config_file.exists():
            self.config_file.write_text(
                json.dumps(asdict(Config()), indent=4), encoding="utf-8"
            )
            print(f"Created default {self.config_file}")
        values = json.loads(self.config_file.read_text(encoding="utf-8"))
        unknown = set(values) - {f.name for f in fields(Config)}
        if unknown:
            raise SystemExit(
                f"Unknown settings in {self.config_file}: {sorted(unknown)}"
            )
        return Config(**values)
