import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model.grounding import build_schema_prompt_and_bindings
from model.transformer import Transformer
from tokenizer.custom_tokenizer import CustomTokenizer
from training.generate_dataset import (
    POSITIONAL_INSERT_TRAINING_EXAMPLES,
    generate_datasets,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "train.jsonl"
VAL_PATH = ROOT / "data" / "raw" / "val.jsonl"
PROCESSED_PATH = ROOT / "data" / "processed"

MODEL_PATH = ROOT / "saved_model.pt"
TOKENIZER_PATH = PROCESSED_PATH / "vocab.json"
METRICS_PATH = PROCESSED_PATH / "training_metrics.json"


DEFAULT_SCHEMA = {
    "employees": ["employee_id", "name", "age", "department", "salary", "city"],
    "customers": ["customer_id", "name", "age", "city"],
}


def _set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _include_positional_insert_examples(examples):
    seen = {
        (item.get("question", "").casefold(), item.get("sql", "").casefold())
        for item in examples
    }
    for item in POSITIONAL_INSERT_TRAINING_EXAMPLES:
        key = (item["question"].casefold(), item["sql"].casefold())
        if key not in seen:
            examples.append(item)
            seen.add(key)
    return examples


def _prepare_canonical_pairs(items):
    pairs = []
    for item in items:
        if item.get("task") == "database_qa":
            pairs.append((
                f"task database_qa question {item['question']}",
                item["answer"],
            ))
            continue

        schema = item.get("schema") or DEFAULT_SCHEMA
        dialect = item.get("dialect", "sqlite")
        source_text, target_text, _ = build_schema_prompt_and_bindings(
            item["question"],
            schema,
            dialect=dialect,
            sql=item["sql"],
        )
        pairs.append((source_text, target_text))
    return pairs


class SQLDataset(Dataset):

    def __init__(self, pairs, tokenizer, max_len=384):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        source_text, target_text = self.pairs[index]
        source = self.tokenizer.encode(source_text)[: self.max_len]
        target = self.tokenizer.encode(target_text)[: self.max_len]
        return torch.tensor(source, dtype=torch.long), torch.tensor(target, dtype=torch.long)


def collate_batch(batch):
    sources, targets = zip(*batch)
    sources = nn.utils.rnn.pad_sequence(sources, batch_first=True, padding_value=0)
    targets = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=0)
    return sources, targets


def _evaluate_loss(model, loader, criterion, vocab_size, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    with torch.no_grad():
        for source, target in loader:
            source = source.to(device)
            target = target.to(device)
            decoder_input = target[:, :-1]
            expected_output = target[:, 1:]

            output = model(source, decoder_input)
            loss = criterion(output.reshape(-1, vocab_size), expected_output.reshape(-1))
            total_loss += loss.item()

            preds = output.argmax(dim=-1)
            mask = expected_output != 0
            correct_tokens += ((preds == expected_output) & mask).sum().item()
            total_tokens += mask.sum().item()

    avg_loss = total_loss / max(1, len(loader))
    token_acc = (correct_tokens / max(1, total_tokens)) * 100.0
    return avg_loss, token_acc


def train(epochs=35, batch_size=32, lr=1.2e-3, patience=8, seed=42, regenerate_data=False):
    _set_seed(seed)
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

    if regenerate_data or not DATA_PATH.exists() or not VAL_PATH.exists():
        generate_datasets(seed=seed)

    raw_train = _load_jsonl(DATA_PATH)
    raw_val = _load_jsonl(VAL_PATH) if VAL_PATH.exists() else []
    if not raw_train:
        raise ValueError("Training dataset is empty.")
    raw_train = _include_positional_insert_examples(raw_train)

    train_pairs = _prepare_canonical_pairs(raw_train)
    val_pairs = _prepare_canonical_pairs(raw_val) if raw_val else train_pairs[:20]

    tokenizer = CustomTokenizer()
    sentences = []
    for src, tgt in train_pairs + val_pairs:
        sentences.append(src)
        sentences.append(tgt)
    tokenizer.build_vocab(sentences)
    tokenizer.save(TOKENIZER_PATH)

    config = {
        "d_model": 192,
        "num_heads": 6,
        "num_layers": 4,
        "hidden_dim": 512,
        "max_len": 384,
        "dropout": 0.12,
        "tie_weights": True,
    }

    train_dataset = SQLDataset(train_pairs, tokenizer, max_len=config["max_len"])
    val_dataset = SQLDataset(val_pairs, tokenizer, max_len=config["max_len"])

    if any(source.startswith("task database_qa ") for source, _ in train_pairs):
        sample_weights = [
            2.0 if source.startswith("task database_qa ") else 1.0
            for source, _ in train_pairs
        ]
        train_sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            collate_fn=collate_batch,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_batch,
        )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer(vocab_size=tokenizer.vocab_size, **config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup_epochs = max(3, epochs // 10)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)

    best_val_loss = float("inf")
    no_improve_epochs = 0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for source, target in train_loader:
            source = source.to(device)
            target = target.to(device)

            decoder_input = target[:, :-1]
            expected_output = target[:, 1:]

            optimizer.zero_grad()
            output = model(source, decoder_input)
            loss = criterion(output.reshape(-1, tokenizer.vocab_size), expected_output.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        train_loss = total_loss / len(train_loader)
        val_loss, val_tok_acc = _evaluate_loss(
            model, val_loader, criterion, tokenizer.vocab_size, device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_token_acc": round(val_tok_acc, 2),
        })

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            no_improve_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tokenizer.vocab_size,
                    "config": config,
                    "seed": seed,
                    "grounded": True,
                    "rich_schema_grounded": True,
                    "schema_grounding_version": "table_qualified_columns_v2",
                    "tokenizer_version": "placeholder_cols_48_v2",
                    "best_val_loss": best_val_loss,
                    "val_token_acc": val_tok_acc,
                },
                MODEL_PATH,
            )
        else:
            no_improve_epochs += 1

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Token Acc: {val_tok_acc:.2f}%"
            )

        if patience and no_improve_epochs >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1} (best val loss: {best_val_loss:.4f})")
            break

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "config": config,
                "train_examples": len(train_pairs),
                "val_examples": len(val_pairs),
                "vocab_size": tokenizer.vocab_size,
                "schema_grounding_version": "table_qualified_columns_v2",
                "tokenizer_version": "placeholder_cols_48_v2",
                "best_val_loss": round(best_val_loss, 4),
                "epochs_completed": len(history),
                "history": history,
            },
            f,
            indent=2,
        )

    print("Training completed!")
    print(f"Best model saved at: {MODEL_PATH} (best val loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    train(regenerate_data=True)
