import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents import AgentOrchestrator
from database import RBACManager, ROLE_READ_ONLY
from database.adapter import DatabaseAdapter
from memory import PersonalizationManager


class PersonalizedUserAssistanceTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "pers_data.db"
        self.pers_path = Path(self.tmpdir.name) / "pers_store.db"
        self.rbac_path = Path(self.tmpdir.name) / "pers_rbac.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE employees (
                    employee_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    salary REAL NOT NULL
                );
                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    sales REAL NOT NULL
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    product_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    order_date TEXT NOT NULL
                );
                INSERT INTO employees VALUES (1, 'Arun', 'IT', 70000.0);
                INSERT INTO products VALUES (1, 'Laptop', 'Electronics', 15000.0), (2, 'Phone', 'Electronics', 9000.0);
                INSERT INTO orders VALUES (101, 1, 15000.0, '2026-01-10'), (102, 2, 9000.0, '2026-02-12');
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.pers = PersonalizationManager(db_path=self.pers_path)
        self.orchestrator = AgentOrchestrator(personalization_manager=self.pers)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_defaults_isolation_privacy_opt_out_and_reset(self):
        # Default preferences for a new user make no unsupported assumptions
        defaults = self.pers.get_preferences("alice")
        self.assertTrue(defaults.is_default)
        self.assertEqual(defaults.explanation_style, "balanced")
        self.assertEqual(defaults.knowledge_level, "intermediate")
        self.assertEqual(defaults.preferred_presentation, "auto")
        self.assertEqual(defaults.table_frequencies, {})

        # Customize alice separately from bob
        self.pers.update_preferences(
            "alice",
            explanation_style="simple",
            knowledge_level="beginner",
            preferred_presentation="chart_first",
            preferred_categories=["sales"],
        )
        self.pers.update_preferences(
            "bob",
            explanation_style="technical",
            knowledge_level="expert",
        )
        self.assertEqual(self.pers.get_preferences("alice").explanation_style, "simple")
        self.assertEqual(self.pers.get_preferences("bob").explanation_style, "technical")

        # Privacy toggle stops interaction recording
        self.pers.update_preferences("bob", learn_from_interactions=False)
        self.pers.record_interaction("bob", tables=["orders"], category="sales")
        self.assertEqual(self.pers.get_preferences("bob").table_frequencies, {})

        # Reset clears customized preferences and learned patterns
        self.pers.record_interaction("alice", tables=["orders"], category="sales")
        self.assertEqual(self.pers.get_preferences("alice").table_frequencies.get("orders"), 1)
        reset = self.pers.reset_preferences("alice", clear_patterns=True)
        self.assertTrue(reset.is_default)
        self.assertEqual(reset.explanation_style, "balanced")
        self.assertEqual(reset.table_frequencies, {})

    def test_adapts_sql_explanations_and_recommendations_for_user_profile(self):
        self.pers.update_preferences(
            "alice",
            explanation_style="simple",
            knowledge_level="beginner",
            preferred_presentation="chart_first",
            preferred_categories=["sales"],
        )
        self.pers.update_preferences(
            "bob",
            explanation_style="technical",
            knowledge_level="expert",
        )

        r_alice = self.orchestrator.run(
            "Show all products",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            user_id="alice",
        )
        r_bob = self.orchestrator.run(
            "Show all products",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            user_id="bob",
        )
        # Same accurate SQL, adapted explanations
        self.assertEqual(r_alice.sql, r_bob.sql)
        self.assertIn("Looks up information from", r_alice.explanation)
        self.assertIn("Checked for safety", r_alice.explanation)
        self.assertIn("Schema and safety checks passed", r_bob.explanation)
        self.assertEqual(r_alice.personalization["explanation_style"], "simple")

        # Record repeated sales / orders interaction for alice -> prioritizes sales recommendations
        self.pers.record_interaction("alice", tables=["orders"], category="sales")
        recs = self.orchestrator.recommend_queries(
            adapter=self.adapter,
            user_id="alice",
            limit=4,
        )
        self.assertTrue(recs.recommendations)
        top_cats = [r.category for r in recs.recommendations[:2]]
        self.assertIn("sales", top_cats)

    def test_personalization_never_bypasses_rbac_permissions(self):
        rbac = RBACManager(db_path=self.rbac_path)
        rbac.create_user("admin", "Admin!123", role="administrator", allowed_tables=["*"])
        admin_ctx = rbac.authenticate("admin", "Admin!123")
        rbac.create_user(
            "restricted_user",
            "User!123",
            role=ROLE_READ_ONLY,
            allowed_tables=["products"],
            acting_user=admin_ctx,
        )
        user_ctx = rbac.authenticate("restricted_user", "User!123")

        # Even if interaction history/preferences mention restricted tables, RBAC blocks them
        self.pers.update_preferences("restricted_user", preferred_categories=["employee_information"])
        self.pers.record_interaction("restricted_user", tables=["employees"], category="employee_information")

        recs = self.orchestrator.recommend_queries(
            adapter=self.adapter,
            auth_ctx=user_ctx,
            limit=4,
        )
        for rec in recs.recommendations:
            self.assertNotIn("employees", rec.tables)

        with self.assertRaises(PermissionError):
            self.orchestrator.execute_read(
                "SELECT * FROM employees",
                self.adapter,
                approved=True,
                auth_ctx=user_ctx,
                rbac_manager=rbac,
                personalization_manager=self.pers,
            )


if __name__ == "__main__":
    unittest.main()
