import json
import re
from collections import Counter


PLACEHOLDER_TOKENS = (
    [f"<tbl_{i}>" for i in range(8)]
    + [f"<col_{i}>" for i in range(48)]
    + [f"<str_{i}>" for i in range(12)]
    + [f"<num_{i}>" for i in range(12)]
)

SQL_CORE_VOCAB_TOKENS = [
    "select", "distinct", "from", "where", "and", "or", "not", "in", "between",
    "like", "is", "null", "as", "join", "inner", "left", "right", "cross", "on",
    "group", "by", "having", "order", "asc", "desc", "limit", "offset",
    "count", "sum", "avg", "min", "max", "coalesce", "ifnull", "nullif",
    "round", "abs", "lower", "upper", "length", "substr", "substring", "strftime",
    "year", "month", "day", "date_format", "case", "when", "then", "else", "end",
    "with", "recursive", "over", "partition", "row_number", "rank", "dense_rank",
    "union", "all", "intersect", "except", "exists",
    "insert", "into", "values", "update", "set", "delete", "replace",
    "on", "conflict", "do", "duplicate", "key", "upsert", "ignore", "returning",
    "create", "table", "alter", "add", "column", "drop", "rename", "to", "truncate",
    "index", "primary", "foreign", "references", "unique", "default",
    "integer", "int", "text", "real", "varchar", "decimal", "date", "datetime", "boolean",
    "full", "outer", "rows", "range", "unbounded", "preceding", "following",
    "lag", "lead", "ntile", "percent_rank", "cume_dist", "first_value",
    "last_value", "nth_value", "cast", "concat", "trim", "extract", "interval",
    "current_date", "current_timestamp", "if", "iif", "json", "regexp",
    "dialect", "mysql", "sqlite", "tables", "pk", "fk", "types", "constraints", "question",
    "(", ")", ",", ".", ";", "=", "<>", "!=", ">", "<", ">=", "<=", "+", "-", "*", "/",
]


class CustomTokenizer:
    """SQL and natural-language tokenizer supporting placeholder tokens, SQL operators, and keywords."""

    def __init__(self):
        self.special_tokens = [
            "<PAD>",
            "<UNK>",
            "<SOS>",
            "<EOS>",
        ] + PLACEHOLDER_TOKENS

        self.word_to_id = {}
        self.id_to_word = {}
        for token in self.special_tokens + SQL_CORE_VOCAB_TOKENS:
            if token not in self.word_to_id:
                idx = len(self.word_to_id)
                self.word_to_id[token] = idx
                self.id_to_word[idx] = token

    def tokenize(self, text):
        tokens = re.findall(
            r"<(?:tbl|col|str|num)_\d+>|'[^']*'|>=|<=|<>|!=|->|"
            r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\w\s]",
            text or "",
            flags=re.IGNORECASE,
        )

        return [
            token if token.startswith("'") else token.lower()
            for token in tokens
        ]

    def build_vocab(self, sentences, min_freq=1):
        counter = Counter()
        for sentence in sentences:
            counter.update(self.tokenize(sentence))

        for word, freq in counter.most_common():
            if freq < min_freq:
                continue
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
        text = re.sub(r"\s*\.\s*", ".", text)
        # Restore spaces before '(' after SQL keywords like IN, VALUES, ON, AS, AND, OR, NOT
        text = re.sub(
            r"\b(in|values|as|on|and|or|not|where|from|set|over|exists)\(",
            r"\1 (",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip()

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
