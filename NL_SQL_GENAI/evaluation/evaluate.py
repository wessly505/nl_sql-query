import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import torch

from database.sql_safety import is_read_only_select, parse_generated_write, quote_identifier
from model.grounding import build_schema_prompt_and_bindings, reconstruct_sql
from model.transformer import Transformer
from tokenizer.custom_tokenizer import CustomTokenizer


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "saved_model.pt"
TOKENIZER_PATH = ROOT / "data" / "processed" / "vocab.json"
VAL_PATH = ROOT / "data" / "raw" / "val.jsonl"
REPORT_PATH = ROOT / "data" / "processed" / "eval_report.json"


def _normalize_sql_for_match(sql):
    cleaned = re.sub(r"`([A-Za-z_][A-Za-z0-9_]*)`", r"\1", sql.strip().rstrip(";"))
    cleaned = re.sub(r"\s+", " ", cleaned).lower()
    return cleaned


def _build_eval_sqlite_db(schema, items):
    """Create an in-memory SQLite DB seeded with values found in the test items."""
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()

    string_pool = defaultdict(list)
    num_pool = defaultdict(list)

    for item in items:
        sql = item["sql"]
        for m in re.finditer(r"`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(?:=|<>|!=|>|<|>=|<=)\s*'([^']*)'", sql):
            string_pool[m.group(1).lower()].append(m.group(2))
        for m in re.finditer(r"`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(?:=|<>|!=|>|<|>=|<=)\s*(\d+(?:\.\d+)?)", sql):
            num_pool[m.group(1).lower()].append(float(m.group(2)))

    for table, columns in schema.items():
        col_defs = []
        for idx, col in enumerate(columns):
            if idx == 0 and col.endswith("_id"):
                col_defs.append(f"{quote_identifier(col)} INTEGER PRIMARY KEY")
            elif any(k in col.lower() for k in ("age", "id", "quantity", "pages", "days")):
                col_defs.append(f"{quote_identifier(col)} INTEGER")
            elif any(k in col.lower() for k in ("salary", "price", "sales", "amount", "bill", "charge", "score", "tax", "budget", "mileage")):
                col_defs.append(f"{quote_identifier(col)} REAL")
            else:
                col_defs.append(f"{quote_identifier(col)} TEXT")
        cur.execute(f"CREATE TABLE {quote_identifier(table)} ({', '.join(col_defs)})")

        for row_idx in range(1, 7):
            row_vals = []
            for col_idx, col in enumerate(columns):
                cl = col.lower()
                if col_idx == 0 and cl.endswith("_id"):
                    unique_pks = list(dict.fromkeys(int(v) for v in num_pool.get(cl, [])))
                    if row_idx - 1 < len(unique_pks):
                        pk_val = unique_pks[row_idx - 1]
                    else:
                        pk_val = (max(unique_pks) if unique_pks else 100) + row_idx
                    row_vals.append(pk_val)
                elif any(k in cl for k in ("age", "quantity", "pages", "days", "_id")):
                    vals = num_pool.get(cl) or [20, 35, 50, 65, 80, 90]
                    row_vals.append(int(vals[(row_idx - 1) % len(vals)]) + row_idx)
                elif any(k in cl for k in ("salary", "price", "sales", "amount", "bill", "charge", "score", "tax", "budget", "mileage")):
                    vals = num_pool.get(cl) or [1000.0, 10000.0, 25000.0, 50000.0, 100000.0, 200000.0]
                    row_vals.append(float(vals[(row_idx - 1) % len(vals)]) + row_idx * 10.0)
                else:
                    vals = string_pool.get(cl) or [f"{col}_{i}" for i in range(1, 5)]
                    row_vals.append(vals[(row_idx - 1) % len(vals)])
            placeholders = ", ".join("?" for _ in columns)
            cur.execute(f"INSERT INTO {quote_identifier(table)} VALUES ({placeholders})", tuple(row_vals))

    conn.commit()
    return conn


def _execution_matches(conn, expected_sql, predicted_sql):
    try:
        cur = conn.cursor()
        cur.execute(expected_sql)
        expected_rows = cur.fetchall()
        cur.execute(predicted_sql)
        predicted_rows = cur.fetchall()
    except Exception:
        return False

    if "order by" in expected_sql.lower():
        return expected_rows == predicted_rows
    return Counter(expected_rows) == Counter(predicted_rows)


def evaluate(test_path=None, beam_size=3, verbose=False):
    target_path = Path(test_path) if test_path else VAL_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {target_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CustomTokenizer()
    tokenizer.load(TOKENIZER_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = Transformer(vocab_size=checkpoint["vocab_size"], **checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open(target_path, "r", encoding="utf-8") as file:
        data = [json.loads(line) for line in file if line.strip()]

    sql_data = [item for item in data if item.get("task") != "database_qa"]
    database_qa_data = [item for item in data if item.get("task") == "database_qa"]

    # Group items by schema signature for execution evaluation
    schema_dbs = {}
    for item in sql_data:
        schema = item["schema"]
        sig = json.dumps(schema, sort_keys=True)
        if sig not in schema_dbs:
            schema_items = [
                x for x in sql_data
                if json.dumps(x["schema"], sort_keys=True) == sig
            ]
            schema_dbs[sig] = _build_eval_sqlite_db(schema, schema_items)

    canonical_correct = 0
    reconstructed_correct = 0
    exec_total = 0
    exec_correct = 0
    valid_sql_count = 0
    category_stats = defaultdict(lambda: {"total": 0, "exact": 0, "exec_total": 0, "exec_ok": 0})
    database_qa_stats = defaultdict(lambda: {"total": 0, "exact": 0})
    database_qa_correct = 0
    sample_failures = []

    sos_id = tokenizer.word_to_id.get("<SOS>", 2)
    eos_id = tokenizer.word_to_id.get("<EOS>", 3)

    for item in database_qa_data:
        category = item.get("category", "database_qa")
        source_text = f"task database_qa question {item['question']}"
        source_tensor = torch.tensor([tokenizer.encode(source_text)], device=device)
        generated = model.generate(
            source_tensor,
            sos_id=sos_id,
            eos_id=eos_id,
            max_len=120,
            beam_size=beam_size,
        )
        predicted_answer = tokenizer.decode(generated.cpu().tolist())
        expected_answer = item["answer"]
        is_exact = tokenizer.tokenize(predicted_answer) == tokenizer.tokenize(expected_answer)

        database_qa_stats[category]["total"] += 1
        if is_exact:
            database_qa_correct += 1
            database_qa_stats[category]["exact"] += 1
        elif len(sample_failures) < 8:
            sample_failures.append({
                "category": category,
                "question": item["question"],
                "expected": expected_answer,
                "predicted": predicted_answer,
            })

        if verbose:
            print(f"\n[{category}] Q: {item['question']}")
            print(f"Expected:  {expected_answer}")
            print(f"Predicted: {predicted_answer}")

    for item in sql_data:
        category = item.get("category", "general")
        schema = item["schema"]
        question = item["question"]
        expected_sql = item["sql"]

        canonical_src, expected_canonical, bindings = build_schema_prompt_and_bindings(
            question, schema, dialect=item.get("dialect", "sqlite"), sql=expected_sql
        )
        source_ids = tokenizer.encode(canonical_src)
        source_tensor = torch.tensor([source_ids], device=device)

        generated = model.generate(
            source_tensor,
            sos_id=sos_id,
            eos_id=eos_id,
            max_len=140,
            beam_size=beam_size,
        )
        pred_canonical = tokenizer.decode(generated.cpu().tolist())

        if tokenizer.tokenize(pred_canonical) == tokenizer.tokenize(expected_canonical):
            canonical_correct += 1

        predicted_sql = ""
        is_exact = False
        is_valid = False
        try:
            predicted_sql = reconstruct_sql(pred_canonical, bindings, quote_identifiers=True)
            if is_read_only_select(predicted_sql):
                is_valid = True
            else:
                parse_generated_write(predicted_sql, schema)
                is_valid = True
        except Exception:
            is_valid = False

        if is_valid:
            valid_sql_count += 1

        if predicted_sql and _normalize_sql_for_match(predicted_sql) == _normalize_sql_for_match(expected_sql):
            reconstructed_correct += 1
            is_exact = True

        cat = category_stats[category]
        cat["total"] += 1
        if is_exact:
            cat["exact"] += 1

        if is_read_only_select(expected_sql):
            exec_total += 1
            cat["exec_total"] += 1
            sig = json.dumps(schema, sort_keys=True)
            if predicted_sql and is_read_only_select(predicted_sql) and _execution_matches(schema_dbs[sig], expected_sql, predicted_sql):
                exec_correct += 1
                cat["exec_ok"] += 1
            elif len(sample_failures) < 8:
                sample_failures.append({
                    "category": category,
                    "question": question,
                    "expected": expected_sql,
                    "predicted": predicted_sql or pred_canonical,
                })
        elif not is_exact and len(sample_failures) < 8:
            sample_failures.append({
                "category": category,
                "question": question,
                "expected": expected_sql,
                "predicted": predicted_sql or pred_canonical,
            })

        if verbose:
            print(f"\n[{category}] Q: {question}")
            print(f"Expected:  {expected_sql}")
            print(f"Predicted: {predicted_sql or pred_canonical}")

    for conn in schema_dbs.values():
        conn.close()

    total = max(1, len(sql_data))
    report = {
        "dataset": str(target_path),
        "total_examples": len(data),
        "sql_examples_evaluated": len(sql_data),
        "database_qa_examples_evaluated": len(database_qa_data),
        "database_qa_exact_match_pct": round(
            (database_qa_correct / max(1, len(database_qa_data))) * 100, 2
        ),
        "canonical_exact_match_pct": round((canonical_correct / total) * 100, 2),
        "reconstructed_exact_match_pct": round((reconstructed_correct / total) * 100, 2),
        "valid_sql_rate_pct": round((valid_sql_count / total) * 100, 2),
        "execution_accuracy_pct": round((exec_correct / max(1, exec_total)) * 100, 2),
        "select_examples_evaluated": exec_total,
        "categories": {
            cat: {
                "total": vals["total"],
                "exact_match_pct": round((vals["exact"] / max(1, vals["total"])) * 100, 2),
                "exec_accuracy_pct": (
                    round((vals["exec_ok"] / vals["exec_total"]) * 100, 2)
                    if vals["exec_total"] else None
                ),
            }
            for cat, vals in sorted(category_stats.items())
        },
        "database_qa_categories": {
            cat: {
                "total": vals["total"],
                "exact_match_pct": round(
                    (vals["exact"] / max(1, vals["total"])) * 100, 2
                ),
            }
            for cat, vals in sorted(database_qa_stats.items())
        },
        "sample_failures": sample_failures,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nEvaluation Dataset: {target_path} ({len(data)} unseen examples)")
    print(f"Canonical Exact Match:     {report['canonical_exact_match_pct']:.2f}%")
    print(f"Reconstructed Exact Match: {report['reconstructed_exact_match_pct']:.2f}%")
    print(f"Valid SQL Syntax/Schema:   {report['valid_sql_rate_pct']:.2f}%")
    print(f"SELECT Execution Accuracy: {report['execution_accuracy_pct']:.2f}% ({exec_correct}/{exec_total})")
    print(
        "Database QA Exact Match:  "
        f"{report['database_qa_exact_match_pct']:.2f}% "
        f"({database_qa_correct}/{len(database_qa_data)})"
    )
    print("\nCategory Breakdown:")
    for cat, metrics in report["categories"].items():
        exec_str = f" | Exec: {metrics['exec_accuracy_pct']:.1f}%" if metrics["exec_accuracy_pct"] is not None else ""
        print(f"  - {cat:16s} ({metrics['total']:3d}): Exact {metrics['exact_match_pct']:5.1f}%{exec_str}")

    if sample_failures:
        print("\nSample Mismatches:")
        for fail in sample_failures[:5]:
            print(f"  [{fail['category']}] {fail['question']}")
            print(f"    Expected : {fail['expected']}")
            print(f"    Predicted: {fail['predicted']}")

    return report


if __name__ == "__main__":
    evaluate()
