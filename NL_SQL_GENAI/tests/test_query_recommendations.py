import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents import (
    AgentOrchestrator,
    QueryRecommendationAgent,
    RecommendationConfig,
)
from agents.recommendation_agent import (
    CATEGORY_CUSTOMERS,
    CATEGORY_EMPLOYEE,
    CATEGORY_FINANCE,
    CATEGORY_INVENTORY,
    CATEGORY_OTHER,
    CATEGORY_SALES,
)
from database.adapter import DatabaseAdapter


class ProactiveQueryRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "rec_test.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE employees (
                    employee_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    salary INTEGER NOT NULL,
                    city TEXT NOT NULL
                );
                INSERT INTO employees VALUES
                    (1, 'Asha', 'IT', 72000, 'Chennai'),
                    (2, 'Vikram', 'HR', 48000, 'Mumbai');

                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL
                );
                INSERT INTO customers VALUES
                    (1, 'Ravi', 'Chennai'),
                    (2, 'Meena', 'Mumbai');

                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    price REAL NOT NULL,
                    stock_quantity INTEGER NOT NULL
                );
                INSERT INTO products VALUES
                    (1, 'Laptop', 'Electronics', 1200, 15),
                    (2, 'Mouse', 'Accessories', 25, 3);

                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    product_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    order_date TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
                    FOREIGN KEY (product_id) REFERENCES products(product_id)
                );
                INSERT INTO orders VALUES
                    (1, 1, 1, 1200, '2026-01-15'),
                    (2, 1, 2, 250, '2026-02-10'),
                    (3, 2, 1, 900, '2026-02-18');

                CREATE TABLE expenses (
                    expense_id INTEGER PRIMARY KEY,
                    category TEXT NOT NULL,
                    amount REAL NOT NULL
                );
                INSERT INTO expenses VALUES (1, 'Cloud', 500);
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.agent = QueryRecommendationAgent()
        self.orchestrator = AgentOrchestrator()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_categorizes_recommendations_and_respects_configurable_limit(self):
        bundle = self.agent.recommend(
            adapter=self.adapter,
            config=RecommendationConfig(limit=3),
        )
        self.assertEqual(len(bundle.recommendations), 3)

        bundle_all = self.agent.recommend(adapter=self.adapter, limit=20)
        self.assertIn(CATEGORY_SALES, bundle_all.categories_present)
        self.assertIn(CATEGORY_CUSTOMERS, bundle_all.categories_present)
        self.assertIn(CATEGORY_FINANCE, bundle_all.categories_present)
        self.assertIn(CATEGORY_INVENTORY, bundle_all.categories_present)
        self.assertIn(CATEGORY_EMPLOYEE, bundle_all.categories_present)

        # Custom unrelated table maps to `other`
        custom_bundle = self.agent.recommend(
            schema={"patients": ["patient_id", "name", "ward", "bill_amount"]},
            limit=5,
        )
        self.assertIn(CATEGORY_OTHER, custom_bundle.categories_present)

    def test_post_result_recommendations_after_total_sales_and_clickable_submission(self):
        resp = self.orchestrator.run(
            "Find the total amount from orders",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            recommendation_limit=4,
        )
        self.assertEqual(resp.status, "ok")
        self.orchestrator.execute_read(
            resp.sql,
            self.adapter,
            approved=True,
            response=resp,
            question="Find the total amount from orders",
            recommendation_limit=4,
        )
        self.assertEqual(len(resp.recommendations), 4)
        rec_texts = " ".join(r["question"].lower() for r in resp.recommendations)
        # Should surface time-series / customer contribution / comparison analyses
        self.assertTrue(
            any(k in rec_texts for k in ("month", "customers", "compare", "top 5"))
        )

        # Clicking a suggested question submits cleanly into the conversational pipeline
        picked = next(
            (
                r["question"]
                for r in resp.recommendations
                if r["analysis_type"] in {"comparison", "ranking"}
            ),
            resp.recommendations[0]["question"],
        )
        followup_resp = self.orchestrator.run(
            picked,
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(followup_resp.status, "ok")
        self.assertTrue(followup_resp.validation_passed)

    def test_avoids_unanswerable_and_duplicate_recommendations(self):
        # Schema with NO date columns and NO `region` column -> no time-based or region questions
        no_date_schema = {
            "items": ["item_id", "title", "category", "price"],
        }
        bundle = self.agent.recommend(schema=no_date_schema, limit=10)
        questions_lower = [r.question.lower() for r in bundle.recommendations]
        self.assertFalse(any("month" in q or "year" in q for q in questions_lower))
        self.assertFalse(any("region" in q for q in questions_lower))

        # Deduplication against history & exclude_questions
        first_bundle = self.agent.recommend(adapter=self.adapter, limit=4)
        first_questions = [r.question for r in first_bundle.recommendations]
        second_bundle = self.agent.recommend(
            adapter=self.adapter,
            history=[{"question": first_questions[0], "sql": ""}],
            exclude_questions=first_questions[1:3],
            limit=4,
        )
        second_questions = [r.question for r in second_bundle.recommendations]
        for excluded in first_questions[:3]:
            self.assertNotIn(excluded, second_questions)

    def test_refreshes_recommendations_when_database_schema_changes(self):
        before = self.agent.recommend(adapter=self.adapter, limit=15)

        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                CREATE TABLE shipments (
                    shipment_id INTEGER PRIMARY KEY,
                    carrier TEXT NOT NULL,
                    shipping_cost REAL NOT NULL,
                    shipped_date TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

        after = self.agent.recommend(adapter=self.adapter, limit=15)
        self.assertNotEqual(before.schema_fingerprint, after.schema_fingerprint)
        all_after_tables = {
            tbl
            for recs in after.by_category.values()
            for rec in recs
            for tbl in rec.tables
        }
        self.assertIn("shipments", all_after_tables)


if __name__ == "__main__":
    unittest.main()
