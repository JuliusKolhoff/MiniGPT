import json
from pathlib import Path
import re
import torch
from typing import Iterable

WORD_PATTERN = re.compile(r" ?\w+| ?[^\w\s]+|\s")


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))


class BPE:
    def __init__(self, vocab_size: int, special_tokens: list[str] | None = None):
        self._vocab_size = vocab_size
        self._merges: list[tuple[str, str]] = []
        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}

        self._specials = special_tokens or []
        for token in self._specials:
            self._add_token(token)

        self._add_token("<unk>")
        self._init_alphabet()

    @classmethod
    def generate_encoded_file(
        cls,
        data_path: str,
        retrain_tokenizer: bool,
        tokenizer_path: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
    ) -> Path:
        """Encode a text file and save the token IDs (optionally retraining)."""
        with open(data_path, "r", encoding="utf-8") as f:
            text = f.read(50_000_000)
        with open("train_data/chat.txt", "r", encoding="utf-8") as f:
            text2 = f.read(50_000_000)

        if retrain_tokenizer:
            tokenizer = cls(vocab_size, special_tokens)
            tokenizer.train([text, text2])
            tokenizer.save(tokenizer_path)
        else:
            tokenizer = cls.load(tokenizer_path)

        out_dir = Path("encoded_train_data")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / (Path(data_path).stem + ".pt")
        out_path2 = out_dir / (Path("train_data/chat.txt").stem + ".pt")

        data = torch.tensor(tokenizer.encode(text), dtype=torch.int16)
        torch.save(data, out_path)
        data = torch.tensor(tokenizer.encode(text2), dtype=torch.int16)
        torch.save(data, out_path2)
        return out_path

    def _init_alphabet(self) -> None:
        for i in range(128):
            self._add_token(chr(i))

    def _add_token(self, token: str) -> int:
        if token in self._vocab:
            return self._vocab[token]
        token_id = len(self._vocab)
        self._vocab[token] = token_id
        self._id_to_token[token_id] = token
        return token_id

    def _split_specials(self, text: str) -> list[str]:
        """Split text so that each special token is its own part."""
        if not self._specials:
            return [text]
        pattern = "(" + "|".join(map(re.escape, self._specials)) + ")"
        return [part for part in re.split(pattern, text) if part]

    # ── Training ─────────────────────────────────────────────
    def train(self, texts: Iterable[str]) -> None:
        word_counts: dict[str, int] = {}
        for text in texts:
            for part in self._split_specials(text):
                if part in self._specials:
                    continue
                for word in WORD_PATTERN.findall(part):
                    word_counts[word] = word_counts.get(word, 0) + 1

        words = [list(word) for word in word_counts]
        counts = list(word_counts.values())

        for ch in sorted({ch for word in words for ch in word}):
            self._add_token(ch)

        while len(self._vocab) < self._vocab_size:
            freqs = self._count_pair_frequencies(words, counts)
            pair = self._find_best_pair(freqs)
            if pair is None:
                return
            self._merges.append(pair)
            self._add_token(self._make_new_token(pair))
            self._merge_pair(words, pair)

    def _count_pair_frequencies(self, words, counts) -> dict[tuple[str, str], int]:
        freqs: dict[tuple[str, str], int] = {}
        for word, count in zip(words, counts):
            for pair in zip(word, word[1:]):
                freqs[pair] = freqs.get(pair, 0) + count
        return freqs

    def _find_best_pair(
        self, freqs: dict[tuple[str, str], int]
    ) -> tuple[str, str] | None:
        return max(freqs, key=lambda pair: freqs[pair], default=None)

    def _merge_pair(self, tokens: list[list[str]], pair: tuple[str, str]) -> None:
        new_token = self._make_new_token(pair)
        for text in tokens:
            i = 0
            while i < len(text) - 1:
                if (text[i], text[i + 1]) == pair:
                    text[i : i + 2] = [new_token]
                i += 1

    def _make_new_token(self, pair: tuple[str, str]) -> str:
        return pair[0] + pair[1]

    # ── Inference ─────────────────────────────────────────────
    def encode(self, text: str) -> list[int]:
        """Split off special tokens, then apply merges to each unique word once."""
        unk = self._vocab["<unk>"]
        cache: dict[str, list[int]] = {}
        ids: list[int] = []
        for part in self._split_specials(text):
            if part in self._specials:
                ids.append(self._vocab[part])
                continue
            for word in WORD_PATTERN.findall(part):
                if word not in cache:
                    tokens = self._apply_merges(list(word))
                    cache[word] = [self._vocab.get(t, unk) for t in tokens]
                ids.extend(cache[word])
        return ids

    def _apply_merges(self, chars: list[str]) -> list[str]:
        """Apply the merge rules in learned order."""
        if not hasattr(self, "_ranks"):
            self._ranks = {p: i for i, p in enumerate(self._merges)}
        while len(chars) > 1:
            pair = min(
                zip(chars, chars[1:]), key=lambda p: self._ranks.get(p, float("inf"))
            )
            if pair not in self._ranks:
                break
            self._merge_pair([chars], pair)
        return chars

    def decode(self, token_ids: list[int]) -> str:
        """Map IDs back to tokens and concatenate."""
        return "".join([self._id_to_token[id] for id in token_ids])

    # ── Vocabulary / state ────────────────────────────────────
    def __len__(self) -> int:
        return len(self._vocab)  # current vocab size

    def __contains__(self, token: str) -> bool:
        return token in self._vocab

    def __getitem__(self, token_id: int) -> str:
        return self._id_to_token[token_id]  # id → token

    @property
    def merges(self) -> list[tuple[str, str]]:  # ordered merge rules
        return list(self._merges)

    @property
    def vocab(self) -> dict[str, int]:
        return self._vocab

    def save(self, path: str) -> None:
        """Persist merges + vocab"""
        data = {
            "vocab_size": self._vocab_size,
            "special_tokens": self._specials,
            "vocab": self._vocab,
            "merges": self._merges,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BPE":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls(data["vocab_size"], data["special_tokens"])
        tokenizer._vocab = data["vocab"]
        tokenizer._id_to_token = {i: t for t, i in data["vocab"].items()}
        tokenizer._merges = [tuple(pair) for pair in data["merges"]]
        return tokenizer
