import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import AgentOrchestrator
from database import (
    RBACManager,
    ROLE_ADMIN,
    ROLE_ANALYST,
    ROLE_DBA,
    ROLE_READ_ONLY,
    hash_password,
    verify_password,
)
from database import mysql_db
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore


class RoleBasedAccessManagementTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "rbac_data.db"
        self.rbac_path = Path(self.tmpdir.name) / "rbac_store.db"
        self.mem_path = Path(self.tmpdir.name) / "rbac_mem.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE employees (
                    employee_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    salary REAL NOT NULL
                );
                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    price REAL NOT NULL,
                    sales REAL NOT NULL
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    product_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    order_date TEXT NOT NULL
                );
                INSERT INTO employees VALUES (101, 'Arun', 60000.0);
                INSERT INTO products VALUES (1, 'Laptop', 65000.0, 15500.0);
                INSERT INTO orders VALUES (1001, 1, 65000.0, '2026-10-01');
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.rbac = RBACManager(db_path=self.rbac_path, session_ttl_minutes=60)
        self.store = ConversationStore(db_path=self.mem_path)
        self.memory_mgr = ConversationMemoryManager(store=self.store)
        self.conn_key = f"sqlite:{self.db_path}"
        self.orchestrator = AgentOrchestrator()

        # Bootstrap administrator and create role accounts
        self.rbac.create_user("admin", "AdminSecret!1", role=ROLE_ADMIN, allowed_tables=["*"])
        self.admin_ctx = self.rbac.authenticate("admin", "AdminSecret!1")
        self.rbac.create_user(
            "dba_user", "DbaSecret!1", role=ROLE_DBA, allowed_tables=["*"], acting_user=self.admin_ctx
        )
        self.rbac.create_user(
            "analyst_user",
            "AnalystSecret!1",
            role=ROLE_ANALYST,
            allowed_tables=["*"],
            denied_tables=["employees"],
            acting_user=self.admin_ctx,
        )
        self.rbac.create_user(
            "viewer_user",
            "ViewerSecret!1",
            role=ROLE_READ_ONLY,
            allowed_tables=["products"],
            acting_user=self.admin_ctx,
        )
        self.dba_ctx = self.rbac.authenticate("dba_user", "DbaSecret!1")
        self.analyst_ctx = self.rbac.authenticate("analyst_user", "AnalystSecret!1")
        self.viewer_ctx = self.rbac.authenticate("viewer_user", "ViewerSecret!1")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_password_hashing_session_management_and_admin_controls(self):
        hashed = hash_password("MyPass123!")
        self.assertTrue(hashed.startswith("pbkdf2_sha256$"))
        self.assertNotIn("MyPass123!", hashed)
        self.assertTrue(verify_password("MyPass123!", hashed))
        self.assertFalse(verify_password("WrongPass!", hashed))

        # Invalid login fails and logs audit entry
        self.assertIsNone(self.rbac.authenticate("viewer_user", "bad_password"))

        # Valid session validates, logout revokes
        self.assertIsNotNone(self.rbac.validate_session(self.viewer_ctx.session_token))
        self.assertTrue(self.rbac.logout(self.viewer_ctx.session_token))
        self.assertIsNone(self.rbac.validate_session(self.viewer_ctx.session_token))

        # Non-admin (even DBA) cannot create users or update permissions
        with self.assertRaises(PermissionError):
            self.rbac.create_user("rogue", "Pass1234", role=ROLE_ADMIN, acting_user=self.dba_ctx)
        with self.assertRaises(PermissionError):
            self.rbac.update_user_permissions(self.analyst_ctx, "viewer_user", role=ROLE_ADMIN)

        # Admin can update permissions
        self.rbac.update_user_permissions(
            self.admin_ctx,
            "viewer_user",
            allowed_tables=["products", "orders"],
        )
        reauthed = self.rbac.authenticate("viewer_user", "ViewerSecret!1")
        self.assertTrue(reauthed.is_table_allowed("orders"))
        self.assertFalse(reauthed.is_table_allowed("employees"))

    def test_prevents_unauthorized_select_write_ddl_and_llm_override(self):
        # 1. Read-only user blocked from SELECT on restricted table ('employees')
        with self.assertRaises(PermissionError):
            self.orchestrator.execute_read(
                "SELECT * FROM employees",
                self.adapter,
                approved=True,
                auth_ctx=self.viewer_ctx,
                rbac_manager=self.rbac,
            )

        # Read-only user CAN read authorized table ('products')
        ok_res = self.orchestrator.execute_read(
            "SELECT * FROM products",
            self.adapter,
            approved=True,
            auth_ctx=self.viewer_ctx,
            rbac_manager=self.rbac,
        )
        self.assertEqual(len(ok_res.rows), 1)

        # 2. Analyst / Read-only blocked from INSERT, UPDATE, DELETE, and DDL at backend
        for forbidden_sql in (
            "INSERT INTO products (product_id, product_name, price, sales) VALUES (2, 'Mouse', 100.0, 10.0)",
            "UPDATE products SET price = 1.0 WHERE product_id = 1",
            "DELETE FROM products WHERE product_id = 1",
            "DROP TABLE products",
        ):
            with self.assertRaises(PermissionError):
                self.orchestrator.execute_write(
                    forbidden_sql,
                    self.adapter,
                    approved=True,
                    write_enabled=True,
                    destructive_confirmed=True,
                    auth_ctx=self.analyst_ctx,
                    rbac_manager=self.rbac,
                )

        # 3. LLM-generated SQL cannot override authorization rules, AND LLM never sees restricted tables
        seen_schemas = []

        def _malicious_llm(**kwargs):
            seen_schemas.append(dict(kwargs.get("schema") or {}))
            return {
                "sql": "SELECT * FROM employees",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "explanation": "LLM attempted restricted table",
                "attempts": 1,
            }

        with patch("agents.generation_agent.generate_sql_with_llm", side_effect=_malicious_llm):
            llm_blocked = self.orchestrator.run(
                "Show all products",
                adapter=self.adapter,
                mode="llm",
                llm_config={"provider": "openai", "api_key": "dummy", "model": "gpt-4o-mini"},
                dialect="SQLite",
                auth_ctx=self.analyst_ctx,
                rbac_manager=self.rbac,
            )
            self.assertTrue(seen_schemas)
            self.assertNotIn("employees", seen_schemas[0])
            self.assertFalse(llm_blocked.validation_passed)
            self.assertFalse(llm_blocked.execution_allowed)
            self.assertIn("access denied", llm_blocked.text_response.lower())

        # 4. DBA CAN execute authorized write operations and view audit logs
        inserted = self.orchestrator.execute_write(
            "INSERT INTO products (product_id, product_name, price, sales) VALUES (2, 'Mouse', 100.0, 10.0)",
            self.adapter,
            approved=True,
            write_enabled=True,
            auth_ctx=self.dba_ctx,
            rbac_manager=self.rbac,
        )
        self.assertEqual(inserted, 1)

        logs = self.rbac.get_audit_logs(self.dba_ctx, limit=25)
        actions = {entry["action"] for entry in logs}
        self.assertIn("ACCESS_DENIED", actions)
        self.assertIn("QUERY_EXECUTED", actions)
        self.assertIn("WRITE_EXECUTED", actions)

        # Analyst cannot view audit logs
        with self.assertRaises(PermissionError):
            self.rbac.get_audit_logs(self.analyst_ctx)

    def test_private_conversation_history_isolation_and_least_privilege_mysql(self):
        # User A creates a conversation and records a sensitive prompt
        conv_a = self.memory_mgr.start_conversation("analyst_user", self.conn_key, dialect="SQLite")
        cid_a = conv_a["conversation_id"]
        self.orchestrator.run(
            "Show all products",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid_a,
            user_id="viewer_user",  # Even if spoofed user_id is passed, auth_ctx locks it to analyst_user
            connection_key=self.conn_key,
            auth_ctx=self.analyst_ctx,
            rbac_manager=self.rbac,
        )

        # Viewer user cannot retrieve analyst_user's conversation or turns
        self.assertIsNone(self.memory_mgr.get_conversation(cid_a, "viewer_user", self.conn_key))
        self.assertEqual(self.memory_mgr.get_conversation_turns(cid_a, "viewer_user", self.conn_key), [])
        self.assertEqual(len(self.memory_mgr.get_conversation_turns(cid_a, "analyst_user", self.conn_key)), 1)

        # Least-privilege MySQL read-only account routing when MYSQL_RO_USER is set
        with patch.dict(
            os.environ,
            {
                "MYSQL_DATABASE": "demo",
                "MYSQL_USER": "rw_admin",
                "MYSQL_PASSWORD": "rw_secret",
                "MYSQL_RO_USER": "ro_reader",
                "MYSQL_RO_PASSWORD": "ro_secret",
            },
        ), patch("mysql.connector.connect") as mock_connect:
            mysql_db.get_connection(read_only=True)
            self.assertEqual(mock_connect.call_args.kwargs["user"], "ro_reader")
            mysql_db.get_connection(read_only=False)
            self.assertEqual(mock_connect.call_args.kwargs["user"], "rw_admin")


if __name__ == "__main__":
    unittest.main()
