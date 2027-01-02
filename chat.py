import sys
import torch
from config import ModelDir
from model import GPTLanguageModel
from tokenizer import BPE

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dir = ModelDir(sys.argv[1])
cfg = model_dir.load_config()
ckpt = torch.load(model_dir.checkpoint, map_location=device, weights_only=True)
tok = BPE.from_dict(ckpt["tokenizer"])
model = GPTLanguageModel(len(tok), **ckpt["params"]).to(device)
model.load_state_dict(ckpt["model"])

history = []
while True:
    history.append(f"Nutzer: {input('Du: ')}\nBot:")
    while (
        len(history) > 1 and len(tok.encode("".join(history))) > model.block_size - 100
    ):
        history.pop(0)
    ids = torch.tensor([tok.encode("".join(history))], device=device)
    start = ids.shape[1]
    answer = ""
    for _ in range(200):
        ids = model.generate(ids, 1, cfg.temperature)
        answer = tok.decode(ids[0, start:].tolist())
        if "<|endoftext|>" in answer or "Nutzer:" in answer:
            break
    answer = answer.split("<|endoftext|>")[0].split("Nutzer:")[0].strip()
    print("Bot:", answer)
    history[-1] += f" {answer}<|endoftext|>\n"
