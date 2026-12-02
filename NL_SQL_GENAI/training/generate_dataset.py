import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

TRAIN_DOMAINS = [
    {
        "schema": {
            "employees": ["employee_id", "name", "age", "department", "salary", "city"],
            "departments": ["department_id", "department_name", "budget", "location"],
        },
        "primary": "employees",
        "singular": "employee",
        "id_col": "employee_id",
        "name_col": "name",
        "cat_col": "department",
        "loc_col": "city",
        "num1": "salary",
        "num2": "age",
        "strings": {
            "name": ["Arun", "Priya", "Kumar", "Divya", "Rahul", "Sneha"],
            "department": ["IT", "HR", "Finance", "Marketing", "Sales"],
            "city": ["Chennai", "Bangalore", "Mumbai", "Hyderabad", "Delhi"],
        },
        "nums": {"salary": [30000, 40000, 50000, 65000, 80000], "age": [22, 25, 30, 35, 40], "employee_id": [101, 102, 103, 104, 105]},
        "join": {
            "left": "employees",
            "right": "departments",
            "on_left": "department",
            "on_right": "department_name",
            "left_col": "name",
            "right_col": "budget",
        },
    },
    {
        "schema": {
            "customers": ["customer_id", "name", "age", "city"],
            "orders": ["order_id", "customer_id", "product_id", "quantity", "amount", "status"],
            "products": ["product_id", "product_name", "category", "price", "sales"],
        },
        "primary": "products",
        "singular": "product",
        "id_col": "product_id",
        "name_col": "product_name",
        "cat_col": "category",
        "loc_col": None,
        "num1": "sales",
        "num2": "price",
        "strings": {
            "product_name": ["Laptop", "Phone", "Monitor", "Keyboard", "Headphones", "Mouse"],
            "category": ["Electronics", "Audio", "Accessories", "Office"],
        },
        "nums": {"sales": [2000, 5000, 10000, 15000], "price": [1200, 4500, 18000, 32000, 65000], "product_id": [1, 2, 3, 4, 5]},
        "join": {
            "left": "orders",
            "right": "customers",
            "on_left": "customer_id",
            "on_right": "customer_id",
            "left_col": "amount",
            "right_col": "name",
        },
    },
    {
        "schema": {
            "customers": ["customer_id", "name", "age", "city"],
            "orders": ["order_id", "customer_id", "product_id", "quantity", "amount", "status"],
        },
        "primary": "orders",
        "singular": "order",
        "id_col": "order_id",
        "name_col": "status",
        "cat_col": "status",
        "loc_col": None,
        "num1": "amount",
        "num2": "quantity",
        "strings": {
            "status": ["Pending", "Shipped", "Delivered", "Cancelled"],
        },
        "nums": {"amount": [500, 1500, 5000, 20000, 50000], "quantity": [1, 2, 3, 5, 10], "order_id": [1001, 1002, 1003, 1004]},
        "join": {
            "left": "orders",
            "right": "customers",
            "on_left": "customer_id",
            "on_right": "customer_id",
            "left_col": "amount",
            "right_col": "city",
        },
    },
    {
        "schema": {
            "students": ["student_id", "name", "age", "grade", "score", "city"],
        },
        "primary": "students",
        "singular": "student",
        "id_col": "student_id",
        "name_col": "name",
        "cat_col": "grade",
        "loc_col": "city",
        "num1": "score",
        "num2": "age",
        "strings": {
            "name": ["Aarav", "Diya", "Kabir", "Meera", "Rohan"],
            "grade": ["A", "B", "C"],
            "city": ["Chennai", "Pune", "Delhi", "Kolkata"],
        },
        "nums": {"score": [60, 75, 85, 90, 95], "age": [18, 19, 20, 21, 22], "student_id": [1, 2, 3, 4, 5]},
    },
    {
        "schema": {
            "invoices": ["invoice_id", "vendor", "category", "total_amount", "tax", "status"],
        },
        "primary": "invoices",
        "singular": "invoice",
        "id_col": "invoice_id",
        "name_col": "vendor",
        "cat_col": "category",
        "loc_col": None,
        "num1": "total_amount",
        "num2": "tax",
        "strings": {
            "vendor": ["Acme", "Globex", "Initech", "Umbrella"],
            "category": ["Cloud", "Hardware", "Consulting", "Travel"],
            "status": ["Paid", "Unpaid", "Overdue"],
        },
        "nums": {"total_amount": [1000, 2500, 10000, 25000], "tax": [100, 250, 500, 1200], "invoice_id": [201, 202, 203, 204]},
    },
    {
        "schema": {
            "books": ["book_id", "title", "author", "genre", "price", "pages"],
        },
        "primary": "books",
        "singular": "book",
        "id_col": "book_id",
        "name_col": "title",
        "cat_col": "genre",
        "loc_col": None,
        "num1": "price",
        "num2": "pages",
        "strings": {
            "title": ["Dune", "Foundation", "Clean Code", "Sapiens"],
            "genre": ["SciFi", "Tech", "History", "Fiction"],
        },
        "nums": {"price": [300, 500, 800, 1200], "pages": [200, 350, 500, 750], "book_id": [11, 12, 13, 14]},
    },
]

# Held-out unseen schemas for honest generalization evaluation
VAL_DOMAINS = [
    {
        "schema": {
            "patients": ["patient_id", "name", "age", "ward", "bill_amount", "city"],
            "admissions": ["admission_id", "patient_id", "doctor", "days", "charge"],
        },
        "primary": "patients",
        "singular": "patient",
        "id_col": "patient_id",
        "name_col": "name",
        "cat_col": "ward",
        "loc_col": "city",
        "num1": "bill_amount",
        "num2": "age",
        "strings": {
            "name": ["Ananya", "Karthik", "Neha", "Suresh"],
            "ward": ["ICU", "General", "Cardiology", "Ortho"],
            "city": ["Chennai", "Mumbai", "Jaipur", "Kochi"],
        },
        "nums": {"bill_amount": [5000, 15000, 40000, 75000], "age": [25, 45, 60, 70], "patient_id": [501, 502, 503, 504]},
        "join": {
            "left": "admissions",
            "right": "patients",
            "on_left": "patient_id",
            "on_right": "patient_id",
            "left_col": "charge",
            "right_col": "name",
        },
    },
    {
        "schema": {
            "vehicles": ["vehicle_id", "model", "fuel_type", "mileage", "price", "city"],
        },
        "primary": "vehicles",
        "singular": "vehicle",
        "id_col": "vehicle_id",
        "name_col": "model",
        "cat_col": "fuel_type",
        "loc_col": "city",
        "num1": "price",
        "num2": "mileage",
        "strings": {
            "model": ["Civic", "Corolla", "Model3", "Swift"],
            "fuel_type": ["Petrol", "Diesel", "Electric", "Hybrid"],
            "city": ["Pune", "Delhi", "Bangalore", "Surat"],
        },
        "nums": {"price": [600000, 1200000, 2500000, 4000000], "mileage": [15, 20, 25, 30], "vehicle_id": [71, 72, 73, 74]},
    },
    {
        "schema": {
            "employees": ["employee_id", "name", "age", "department", "salary", "city"],
            "customers": ["customer_id", "name", "age", "city"],
        },
        "primary": "employees",
        "singular": "employee",
        "id_col": "employee_id",
        "name_col": "name",
        "cat_col": "department",
        "loc_col": "city",
        "num1": "salary",
        "num2": "age",
        "strings": {
            "name": ["Vikram", "Lakshmi", "Ramesh"],
            "department": ["IT", "Finance", "Operations"],
            "city": ["Chennai", "Delhi", "Pune"],
        },
        "nums": {"salary": [45000, 55000, 70000], "age": [27, 33, 38], "employee_id": [108, 109, 110]},
    },
]


def _build_examples_for_domain(domain, rng):
    schema = domain["schema"]
    t = domain["primary"]
    s = domain["singular"]
    id_col = domain["id_col"]
    name_col = domain["name_col"]
    cat_col = domain["cat_col"]
    loc_col = domain["loc_col"]
    n1 = domain["num1"]
    n2 = domain["num2"]

    samples = []

    def add(category, question, sql):
        samples.append({
            "category": category,
            "schema": schema,
            "question": question,
            "sql": sql,
        })

    # 1. SELECT * & projections
    for q in (
        f"Show all {t}",
        f"List all {t}",
        f"Display every row from {t}",
        f"Get all records in {t}",
    ):
        add("select_all", q, f"SELECT * FROM `{t}`")

    for q in (
        f"Show only {name_col} and {n1} from {t}",
        f"Get {name_col} and {n1} of {t}",
        f"List only {name_col}, {n1} from {t}",
    ):
        add("select_cols", q, f"SELECT `{name_col}`, `{n1}` FROM `{t}`")

    add("distinct", f"Show unique {cat_col} from {t}", f"SELECT DISTINCT `{cat_col}` FROM `{t}`")
    add("distinct", f"List distinct {cat_col} values in {t}", f"SELECT DISTINCT `{cat_col}` FROM `{t}`")

    # 2. Numeric & string filters
    for v in rng.sample(domain["nums"][n1], k=min(3, len(domain["nums"][n1]))):
        add("filter", f"Find {t} whose {n1} is greater than {v}", f"SELECT * FROM `{t}` WHERE `{n1}` > {v}")
        add("filter", f"Show {t} with {n1} less than {v}", f"SELECT * FROM `{t}` WHERE `{n1}` < {v}")
        add("filter", f"List {t} where {n1} is at least {v}", f"SELECT * FROM `{t}` WHERE `{n1}` >= {v}")
        add("filter", f"Get {t} where {n1} is at most {v}", f"SELECT * FROM `{t}` WHERE `{n1}` <= {v}")

    for v in rng.sample(domain["nums"][n2], k=min(2, len(domain["nums"][n2]))):
        add("filter", f"Show {t} where {n2} > {v}", f"SELECT * FROM `{t}` WHERE `{n2}` > {v}")
        add("filter", f"Find {t} with {n2} != {v}", f"SELECT * FROM `{t}` WHERE `{n2}` <> {v}")

    v_low, v_high = sorted(rng.sample(domain["nums"][n2], 2))
    add("filter", f"Show {t} where {n2} is between {v_low} and {v_high}", f"SELECT * FROM `{t}` WHERE `{n2}` BETWEEN {v_low} AND {v_high}")
    add("filter", f"Find {t} with {n2} between {v_low} and {v_high}", f"SELECT * FROM `{t}` WHERE `{n2}` BETWEEN {v_low} AND {v_high}")

    cat_vals = domain["strings"][cat_col]
    for cv in cat_vals[:3]:
        add("filter", f"Show {t} where {cat_col} is '{cv}'", f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv}'")
        add("filter", f"Find {t} in {cv} {cat_col}", f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv}'")
        add("filter", f"Show {t} where {cat_col} is not '{cv}'", f"SELECT * FROM `{t}` WHERE `{cat_col}` <> '{cv}'")

    if len(cat_vals) >= 2:
        c1, c2 = cat_vals[0], cat_vals[1]
        add("filter", f"Show {t} where {cat_col} in '{c1}', '{c2}'", f"SELECT * FROM `{t}` WHERE `{cat_col}` IN ('{c1}', '{c2}')")

    name_val = domain["strings"][name_col][0]
    add("filter", f"Find {t} where {name_col} contains '{name_val[:3]}'", f"SELECT * FROM `{t}` WHERE `{name_col}` LIKE '%{name_val[:3]}%'")
    add("filter", f"Show {t} where {cat_col} is null", f"SELECT * FROM `{t}` WHERE `{cat_col}` IS NULL")
    add("filter", f"Show {t} where {cat_col} is not null", f"SELECT * FROM `{t}` WHERE `{cat_col}` IS NOT NULL")

    if loc_col and loc_col in domain["strings"]:
        for city_v in domain["strings"][loc_col][:3]:
            add("filter", f"Show {t} from {city_v}", f"SELECT * FROM `{t}` WHERE `{loc_col}` = '{city_v}'")
            add("filter", f"List {t} where {loc_col} = '{city_v}'", f"SELECT * FROM `{t}` WHERE `{loc_col}` = '{city_v}'")

    # 3. Compound AND / OR filters
    nv1 = domain["nums"][n1][1]
    nv2 = domain["nums"][n2][1]
    cv1 = cat_vals[0]
    cv2 = cat_vals[1] if len(cat_vals) > 1 else cat_vals[0]
    add(
        "filter_compound",
        f"Show {t} where {n1} > {nv1} and {cat_col} = '{cv1}'",
        f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} AND `{cat_col}` = '{cv1}'",
    )
    add(
        "filter_compound",
        f"Find {t} where {n1} >= {nv1} and {n2} < {nv2}",
        f"SELECT * FROM `{t}` WHERE `{n1}` >= {nv1} AND `{n2}` < {nv2}",
    )
    add(
        "filter_compound",
        f"Show {t} where {n1} > {nv1} or {n2} < {nv2}",
        f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} OR `{n2}` < {nv2}",
    )
    add(
        "filter_compound",
        f"Find {t} where {cat_col} = '{cv1}' or {cat_col} = '{cv2}'",
        f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv1}' OR `{cat_col}` = '{cv2}'",
    )

    # 4. Aggregates
    add("aggregate", f"Count all {t}", f"SELECT COUNT(*) AS row_count FROM `{t}`")
    add("aggregate", f"How many {t} are there", f"SELECT COUNT(*) AS row_count FROM `{t}`")
    add("aggregate", f"Count {t} where {cat_col} = '{cv1}'", f"SELECT COUNT(*) AS row_count FROM `{t}` WHERE `{cat_col}` = '{cv1}'")
    add("aggregate", f"Find the average {n1} of {t}", f"SELECT AVG(`{n1}`) AS average_value FROM `{t}`")
    add("aggregate", f"Calculate total {n1} of {t}", f"SELECT SUM(`{n1}`) AS total_value FROM `{t}`")
    add("aggregate", f"Show the maximum {n1} in {t}", f"SELECT MAX(`{n1}`) AS extreme_value FROM `{t}`")
    add("aggregate", f"Show the minimum {n1} in {t}", f"SELECT MIN(`{n1}`) AS extreme_value FROM `{t}`")

    # 5. GROUP BY + HAVING
    add("group_by", f"Find the number of {t} in each {cat_col}", f"SELECT `{cat_col}`, COUNT(*) AS row_count FROM `{t}` GROUP BY `{cat_col}`")
    add("group_by", f"Count {t} grouped by {cat_col}", f"SELECT `{cat_col}`, COUNT(*) AS row_count FROM `{t}` GROUP BY `{cat_col}`")
    add("group_by", f"Show average {n1} for each {cat_col} in {t}", f"SELECT `{cat_col}`, AVG(`{n1}`) AS average_value FROM `{t}` GROUP BY `{cat_col}`")
    add("group_by", f"Show total {n1} per {cat_col} in {t}", f"SELECT `{cat_col}`, SUM(`{n1}`) AS total_value FROM `{t}` GROUP BY `{cat_col}`")
    add(
        "group_by",
        f"Show total {n1} per {cat_col} in {t} ordered by total_value desc",
        f"SELECT `{cat_col}`, SUM(`{n1}`) AS total_value FROM `{t}` GROUP BY `{cat_col}` ORDER BY total_value DESC",
    )
    add(
        "group_by",
        f"Find {cat_col} with average {n1} greater than {nv1} in {t}",
        f"SELECT `{cat_col}`, AVG(`{n1}`) AS average_value FROM `{t}` GROUP BY `{cat_col}` HAVING AVG(`{n1}`) > {nv1}",
    )

    # 6. ORDER BY + LIMIT
    add("order_limit", f"Sort {t} by {n1} in descending order", f"SELECT * FROM `{t}` ORDER BY `{n1}` DESC")
    add("order_limit", f"Sort {t} by {n1} ascending", f"SELECT * FROM `{t}` ORDER BY `{n1}` ASC")
    add("order_limit", f"Show {t} where {n1} > {nv1} ordered by {n1} desc", f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} ORDER BY `{n1}` DESC")
    for k in (3, 5, 10):
        add("order_limit", f"Show top {k} {t} by {n1}", f"SELECT * FROM `{t}` ORDER BY `{n1}` DESC LIMIT {k}")
        add("order_limit", f"Show bottom {k} {t} by {n1}", f"SELECT * FROM `{t}` ORDER BY `{n1}` ASC LIMIT {k}")

    # 7. JOINs (if multi-table domain)
    if "join" in domain:
        j = domain["join"]
        lt, rt = j["left"], j["right"]
        lo, ro = j["on_left"], j["on_right"]
        lc, rc = j["left_col"], j["right_col"]
        add(
            "join",
            f"Show {rt} {rc} and {lt} {lc}",
            f"SELECT `{rt}`.`{rc}`, `{lt}`.`{lc}` FROM `{lt}` INNER JOIN `{rt}` ON `{lt}`.`{lo}` = `{rt}`.`{ro}`",
        )
        add(
            "join",
            f"Show total {lc} for each {rc} across {lt} and {rt}",
            f"SELECT `{rt}`.`{rc}`, SUM(`{lt}`.`{lc}`) AS total_value FROM `{lt}` INNER JOIN `{rt}` ON `{lt}`.`{lo}` = `{rt}`.`{ro}` GROUP BY `{rt}`.`{rc}`",
        )

    # 8. INSERT / UPDATE / DELETE
    id_v = domain["nums"][id_col][0]
    add(
        "insert",
        f"Insert a row into {t} with {name_col} = '{name_val}', {n1} = {nv1}",
        f"INSERT INTO `{t}` (`{name_col}`, `{n1}`) VALUES ('{name_val}', {nv1})",
    )
    add(
        "insert",
        f"Add a new {s} into {t} with {id_col} = {id_v}, {name_col} = '{name_val}', {cat_col} = '{cv1}'",
        f"INSERT INTO `{t}` (`{id_col}`, `{name_col}`, `{cat_col}`) VALUES ({id_v}, '{name_val}', '{cv1}')",
    )
    add(
        "update",
        f"Update {t} set {n1} = {nv1} where {id_col} = {id_v}",
        f"UPDATE `{t}` SET `{n1}` = {nv1} WHERE `{id_col}` = {id_v}",
    )
    add(
        "update",
        f"Change {cat_col} to '{cv2}' in {t} where {id_col} = {id_v}",
        f"UPDATE `{t}` SET `{cat_col}` = '{cv2}' WHERE `{id_col}` = {id_v}",
    )
    add(
        "update",
        f"Update {t} set {cat_col} = '{cv2}', {n1} = {nv1} where {name_col} = '{name_val}'",
        f"UPDATE `{t}` SET `{cat_col}` = '{cv2}', `{n1}` = {nv1} WHERE `{name_col}` = '{name_val}'",
    )
    add(
        "delete",
        f"Delete from {t} where {id_col} = {id_v}",
        f"DELETE FROM `{t}` WHERE `{id_col}` = {id_v}",
    )
    add(
        "delete",
        f"Remove {s} with {id_col} = {id_v}",
        f"DELETE FROM `{t}` WHERE `{id_col}` = {id_v}",
    )

    # 9. DDL
    add("ddl", f"Add column notes VARCHAR(100) to {t}", f"ALTER TABLE `{t}` ADD COLUMN `notes` VARCHAR(100)")
    add("ddl", f"Drop column {cat_col} from {t}", f"ALTER TABLE `{t}` DROP COLUMN `{cat_col}`")
    add("ddl", f"Rename column {name_col} to full_name in {t}", f"ALTER TABLE `{t}` RENAME COLUMN `{name_col}` TO `full_name`")
    add("ddl", f"Drop table {t}", f"DROP TABLE `{t}`")

    return samples


def generate_datasets(seed=42):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    train_samples = []
    for domain in TRAIN_DOMAINS:
        train_samples.extend(_build_examples_for_domain(domain, rng))

    val_samples = []
    for domain in VAL_DOMAINS:
        val_samples.extend(_build_examples_for_domain(domain, rng))

    # Deduplicate by (question, sql)
    seen = set()
    unique_train = []
    for item in train_samples:
        key = (item["question"].lower(), item["sql"].lower())
        if key not in seen:
            seen.add(key)
            unique_train.append(item)

    unique_val = []
    for item in val_samples:
        key = (item["question"].lower(), item["sql"].lower())
        if key not in seen:
            seen.add(key)
            unique_val.append(item)

    rng.shuffle(unique_train)
    rng.shuffle(unique_val)

    train_path = RAW_DIR / "train.jsonl"
    val_path = RAW_DIR / "val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for item in unique_train:
            f.write(json.dumps(item) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for item in unique_val:
            f.write(json.dumps(item) + "\n")

    print(f"Generated {len(unique_train)} train examples -> {train_path}")
    print(f"Generated {len(unique_val)} val examples -> {val_path}")
    return train_path, val_path


if __name__ == "__main__":
    generate_datasets()
