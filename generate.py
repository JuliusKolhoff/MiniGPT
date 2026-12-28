import argparse

import torch

from model import GPTLanguageModel
from tokenizer import CharTokenizer

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', default='\n')
    parser.add_argument('--tokens', type=int, default=500)
    args = parser.parse_args()

    tokenizer = CharTokenizer.load('tokenizer.json')
    model = GPTLanguageModel(tokenizer.vocab_size).to(device)

    state = torch.load('model.pt', map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    context = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(context, max_new_tokens=args.tokens)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == '__main__':
    main()