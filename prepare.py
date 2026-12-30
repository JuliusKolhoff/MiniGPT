import json
from pathlib import Path

from tokenizer import BPE
import train

data_path = "train_data/chat_formatted.txt"
tokenizer_path = "whatsapp_bpe.json"

out_path = BPE.generate_encoded_file(
    data_path,
    retrain_tokenizer=False,
    tokenizer_path=tokenizer_path,
    vocab_size=1000,
    special_tokens=[
        "<|next|>",
        "<|ende|>",
        "Maksym T:",
        "Samuel:",
        "Sarah:",
        "Muris:",
        "Du:",
        "Alex:",
        "Kiyan:",
    ],
)

config = {
    "batch_size": 64,
    "max_iters": 3000,
    "eval_interval": 100,
    "eval_iters": 100,
    "learning_rate": 5e-4,
    "block_size": 128,
    "n_embd": 192,
    "n_head": 6,
    "n_layer": 4,
    "dropout": 0.3,
    "temperature": 0.6,
}

with open("config.json", "w") as f:
    json.dump(config, f, indent=4)

train.main(out_path, tokenizer_path, config)
