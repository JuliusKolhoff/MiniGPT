import json
import re
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush

# WORD_PATTERN = re.compile(r" ?\w+| ?[^\w\s]+|\s")

WORD_PATTERN = re.compile(r" +(?= )| ?\w+| ?[^\w\s]+|\s")  # allow merged spaces


def _merge(tokens, pair):
    i = 0
    while i < len(tokens) - 1:
        if (tokens[i], tokens[i + 1]) == pair:
            tokens[i : i + 2] = [pair[0] + pair[1]]
        i += 1


class BPE:
    def __init__(self, vocab, merges, specials: list[str]):
        self.vocab = vocab
        self.merges = [tuple(p) for p in merges]
        self.specials = specials
        self._ranks = {p: i for i, p in enumerate(self.merges)}
        self._id_to_token = {i: t for t, i in vocab.items()}
        ordered = sorted(specials, key=len, reverse=True)
        self._split = "(" + "|".join(map(re.escape, ordered)) + ")" if ordered else None

    def __len__(self):
        return len(self.vocab)

    def _parts(self, text):
        return [p for p in re.split(self._split, text) if p] if self._split else [text]

    @classmethod
    def train(cls, text, vocab_size, specials):
        base = cls({}, [], specials)
        counts = Counter(
            word
            for part in base._parts(text)
            if part not in specials
            for word in WORD_PATTERN.findall(part)
        )
        words = [list(w) for w in counts]
        alphabet = [chr(i) for i in range(128)] + sorted({c for w in words for c in w})
        vocab = {}
        for token in [*specials, "<unk>", *alphabet]:
            vocab.setdefault(token, len(vocab))

        freqs = list(counts.values())
        pairs, where = Counter(), defaultdict(set)  # pair -> indices of words
        for i, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pairs[pair] += freqs[i]
                where[pair].add(i)
        heap = [(-c, p) for p, c in pairs.items()]
        heapify(heap)

        merges = []
        while len(vocab) < vocab_size and heap:
            count, best = heappop(heap)
            if count == 0 or -count != pairs[best]:
                continue  # outdated heap entry
            merges.append(best)
            vocab.setdefault(best[0] + best[1], len(vocab))
            changed = set()
            for i in where.pop(best):
                word, n = words[i], freqs[i]
                for p in zip(word, word[1:]):
                    pairs[p] -= n
                    changed.add(p)
                _merge(word, best)
                for p in zip(word, word[1:]):
                    pairs[p] += n
                    where[p].add(i)
                    changed.add(p)
            for p in changed:
                if pairs[p] > 0:
                    heappush(heap, (-pairs[p], p))
        return cls(vocab, merges, specials)

    def encode(self, text):
        unk = self.vocab["<unk>"]
        cache, ids = {}, []
        for part in self._parts(text):
            if part in self.specials:
                ids.append(self.vocab[part])
                continue
            for word in WORD_PATTERN.findall(part):
                if word not in cache:
                    tokens = list(word)
                    while len(tokens) > 1:
                        pair = min(
                            zip(tokens, tokens[1:]),
                            key=lambda p: self._ranks.get(p, float("inf")),
                        )
                        if pair not in self._ranks:
                            break
                        _merge(tokens, pair)
                    cache[word] = [self.vocab.get(t, unk) for t in tokens]
                ids.extend(cache[word])
        return ids

    def decode(self, ids):
        return "".join(self._id_to_token[i] for i in ids)

    def to_dict(self):
        return {
            "vocab": self.vocab,
            "merges": [list(p) for p in self.merges],
            "specials": self.specials,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["vocab"], data["merges"], data["specials"])

    def save(self, path):
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
