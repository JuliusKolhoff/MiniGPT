import torch

from model import GPTLanguageModel
from tokenizer import BPE

# Default training hyperparameters
_DEFAULT_CONFIG = {
    "batch_size": 64,
    "max_iters": 1500,
    "eval_interval": 500,
    "eval_iters": 200,
    "learning_rate": 3e-4,
    "block_size": 256,
    "n_embd": 384,
    "n_head": 6,
    "n_layer": 6,
    "dropout": 0.2,
    "temperature": 0.8,
}

device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data, block_size, batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.long().to(device), y.long().to(device)


@torch.no_grad()
def estimate_loss(model, splits, eval_iters):
    out = {}
    model.eval()
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            _, loss = model(*get_batch(data, model.block_size, model.batch_size))
            losses[k] = loss.item()
        out[name] = losses.mean()
    model.train()
    return out


def main(data_path, tokenizer_path, config=None):
    torch.manual_seed(1337)

    model_path = "wa_model.pt"

    cfg = {**_DEFAULT_CONFIG, **(config or {})}

    tokenizer = BPE.load(tokenizer_path)
    data = torch.load(data_path)

    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    # Instantiate model with requested hyperparameters
    model_params = {
        "block_size": cfg["block_size"],
        "n_embd": cfg["n_embd"],
        "n_head": cfg["n_head"],
        "n_layer": cfg["n_layer"],
        "dropout": cfg["dropout"],
        "temperature": cfg["temperature"],
    }
    model = GPTLanguageModel(len(tokenizer), **model_params).to(device)
    model.batch_size = cfg["batch_size"]  # expose for estimate_loss

    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    best_val = float("inf")
    for step in range(cfg["max_iters"]):
        if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"] - 1:
            losses = estimate_loss(model, splits, cfg["eval_iters"])
            print(
                f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
            )
            val_loss = losses["val"]
            if val_loss < best_val:
                # print(f"Saved new best: {best_val:.4f} -> {val_loss:.4f}")
                best_val = val_loss
                torch.save(model.state_dict(), model_path)

        _, loss = model(*get_batch(splits["train"], model.block_size, model.batch_size))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    main("encoded_train_data/chat_formatted.pt", "whatsapp_bpe.json")
