import torch

from model import GPTLanguageModel, block_size
from tokenizer import BPE

batch_size = 64
max_iters = 3000
eval_interval = 500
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

    # with open(data_path, "r", encoding="utf-8") as f:
    #     text = f.read()

    with open("train_data/TinyStories-train.txt", "r", encoding="utf-8") as f:
        text = f.read(100_000_000)

    tokenizer = BPE(5000, ["<|endoftext|>"])
    tokenizer.train([text])
    tokenizer.save("bpe.json")

    tokenizer = BPE.load("bpe.json")
    # print(len(tokenizer), len(tokenizer.merges))

    # encode in chunks and store as int16 to save a lot of RAM
    chunk = 10_000_000
    data = torch.cat(
        [
            torch.tensor(tokenizer.encode(text[i : i + chunk]), dtype=torch.int16)
            for i in range(0, len(text), chunk)
        ]
    )
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    model = GPTLanguageModel(len(tokenizer)).to(device)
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
