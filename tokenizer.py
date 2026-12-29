import json
import re
import string
from typing import Iterable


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
        tokens = [
            list(part)
            for text in texts
            for part in self._split_specials(text)
            if part not in self._specials
        ]

        for ch in sorted({ch for text in tokens for ch in text}):
            self._add_token(ch)

        while len(self._vocab) < self._vocab_size:
            freqs = self._count_pair_frequencies(tokens)
            pair = self._find_best_pair(freqs)
            if pair is None:
                return
            self._merges.append(pair)
            self._add_token(self._make_new_token(pair))
            self._merge_pair(tokens, pair)

    def _count_pair_frequencies(
        self, tokens: list[list[str]]
    ) -> dict[tuple[str, str], int]:
        result: dict[tuple[str, str], int] = {}
        for text in tokens:
            for a, b in zip(text, text[1:]):
                result[(a, b)] = result.get((a, b), 0) + 1
        return result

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
        """Split off special tokens, then apply merges to the rest."""
        parts = self._split_specials(text)

        unk = self._vocab["<unk>"]
        ids = []
        for part in parts:
            if part in self._specials:
                ids.append(self._vocab[part])
            else:
                tokens = self._apply_merges(list(part))
                ids.extend(self._vocab.get(t, unk) for t in tokens)
        return ids

    def _apply_merges(self, chars: list[str]) -> list[str]:
        """Apply the merge rules in learned order."""
        for pair in self._merges:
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
