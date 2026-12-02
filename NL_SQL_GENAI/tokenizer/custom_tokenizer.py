import json
import re
from collections import Counter


PLACEHOLDER_TOKENS = (
    [f"<tbl_{i}>" for i in range(6)]
    + [f"<col_{i}>" for i in range(16)]
    + [f"<str_{i}>" for i in range(8)]
    + [f"<num_{i}>" for i in range(8)]
)


class CustomTokenizer:
    """SQL and natural-language tokenizer supporting placeholder tokens and multi-char operators."""

    def __init__(self):
        self.special_tokens = [
            "<PAD>",
            "<UNK>",
            "<SOS>",
            "<EOS>",
        ] + PLACEHOLDER_TOKENS

        self.word_to_id = {
            token: index
            for index, token in enumerate(self.special_tokens)
        }

        self.id_to_word = {
            index: token
            for index, token in enumerate(self.special_tokens)
        }

    def tokenize(self, text):
        tokens = re.findall(
            r"<(?:tbl|col|str|num)_\d+>|'[^']*'|>=|<=|<>|!=|"
            r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\w\s]",
            text,
            flags=re.IGNORECASE,
        )

        return [
            token if token.startswith("'") else token.lower()
            for token in tokens
        ]

    def build_vocab(self, sentences):
        counter = Counter()
        for sentence in sentences:
            counter.update(self.tokenize(sentence))

        for word, _ in counter.most_common():
            if word not in self.word_to_id:
                idx = len(self.word_to_id)
                self.word_to_id[word] = idx
                self.id_to_word[idx] = word

    def encode(self, text):
        tokens = self.tokenize(text)
        unk_id = self.word_to_id["<UNK>"]
        ids = [
            self.word_to_id.get(token, unk_id)
            for token in tokens
        ]
        return [
            self.word_to_id["<SOS>"]
        ] + ids + [
            self.word_to_id["<EOS>"]
        ]

    def decode(self, ids):
        tokens = []
        for idx in ids:
            word = self.id_to_word.get(int(idx), "<UNK>")
            if word == "<EOS>":
                break
            if word not in {"<SOS>", "<PAD>"}:
                tokens.append(word)
        return self.detokenize(tokens)

    def detokenize(self, tokens):
        text = " ".join(tokens)
        text = re.sub(r"\s+\(", "(", text)
        text = re.sub(r"\s+([,.;)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)
        return text

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.word_to_id, file, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as file:
            self.word_to_id = json.load(file)
        self.id_to_word = {
            int(idx): word
            for word, idx in self.word_to_id.items()
        }

    @property
    def vocab_size(self):
        return len(self.word_to_id)
