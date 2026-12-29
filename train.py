import torch

from model import GPTLanguageModel, block_size
from tokenizer import BPE

batch_size = 64
max_iters = 12000
eval_interval = 1000
eval_iters = 200
learning_rate = 3e-4
data_path = "train_data/TinyStories-train.txt"
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.long().to(device), y.long().to(device)


@torch.no_grad()
def estimate_loss(model, splits):
    out = {}
    model.eval()
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            _, loss = model(*get_batch(data))
            losses[k] = loss.item()
        out[name] = losses.mean()
    model.train()
    return out


def main():
    torch.manual_seed(1337)

    tokenizer = BPE.load("bpe.json")
    data = torch.load("encoded_train_data/TinyStories-train.pt")

    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    model = GPTLanguageModel(len(tokenizer)).to(device)
    model.load_state_dict(
        torch.load("model.pt", map_location=device, weights_only=True)
    )
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model, splits)
            print(
                f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
            )
            torch.save(model.state_dict(), "model.pt")

        _, loss = model(*get_batch(splits["train"]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), "model.pt")


if __name__ == "__main__":
    main()
