import io
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path

from agents import (
    AgentOrchestrator,
    INTENT_REPORT,
    ReportConfig,
)
from database.adapter import DatabaseAdapter


class AutomatedReportGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "report_test.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE sales_data (
                    sale_id INTEGER PRIMARY KEY,
                    sale_date TEXT NOT NULL,
                    region TEXT NOT NULL,
                    sales REAL NOT NULL
                );
                INSERT INTO sales_data VALUES
                    (1, '2025-11-10', 'South', 7000.0),
                    (2, '2026-01-15', 'South', 12000.0),
                    (3, '2026-01-20', 'North', 8000.0),
                    (4, '2026-02-15', 'South', 15000.0),
                    (5, '2026-02-22', 'North', 9500.0),
                    (6, '2026-03-10', 'South', 18000.0),
                    (7, '2026-03-18', 'North', 11000.0);
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.orchestrator = AgentOrchestrator()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_generates_monthly_sales_report_for_2026_with_pdf_and_excel(self):
        # Prompt 10 Example: "Generate a monthly sales report for 2026."
        resp = self.orchestrator.run(
            "Generate a monthly sales report for 2026.",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )

        self.assertEqual(resp.intent, INTENT_REPORT)
        self.assertEqual(resp.answer_type, "report", resp.text_response)
        self.assertEqual(resp.status, "ok", (resp.report or {}).get("error_message") or resp.text_response)
        self.assertIsNotNone(resp.report)

        rep = resp.report
        self.assertEqual(rep["status"], "ok")
        self.assertIn("2026", rep["title"])
        self.assertTrue(rep["generated_at"])
        self.assertIn("SQLite", rep["database_context"])
        self.assertEqual(rep["original_question"], "Generate a monthly sales report for 2026.")
        self.assertIn("2026", rep["sql_used"])
        self.assertTrue(any("2026" in f for f in rep["filters_applied"]))
        self.assertEqual(rep["total_rows"], 3)
        self.assertTrue(rep["summary"])
        self.assertIsNotNone(rep["chart_png_bytes"])
        self.assertTrue(rep["chart_png_bytes"].startswith(b"\x89PNG"))

        # Valid PDF output
        self.assertIsNotNone(rep["pdf_bytes"])
        self.assertTrue(rep["pdf_bytes"].startswith(b"%PDF-"))

        # Valid multi-sheet Excel (.xlsx) output
        self.assertIsNotNone(rep["xlsx_bytes"])
        with zipfile.ZipFile(io.BytesIO(rep["xlsx_bytes"]), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("xl/workbook.xml", names)
            self.assertIn("xl/worksheets/sheet1.xml", names)
            self.assertIn("xl/worksheets/sheet2.xml", names)
            sheet1 = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            sheet2 = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
            self.assertIn("Monthly Sales Report (2026)", sheet1)
            self.assertIn("2026-01", sheet2)
            self.assertIn("2026-03", sheet2)

    def test_supports_category_filters_excel_preference_and_large_dataset_bounds(self):
        resp = self.orchestrator.run(
            "Create an Excel report of sales by region for 2026",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            report_config=ReportConfig(max_rows=100, pdf_max_table_rows=20, preview_rows=10),
        )
        self.assertEqual(resp.status, "ok", (resp.report or {}).get("error_message") or resp.text_response)
        self.assertEqual(resp.report["preferred_format"], "xlsx")
        self.assertIn("region", resp.report["columns"])
        self.assertEqual(resp.report["total_rows"], 2, resp.report["sql_used"])  # South & North

        # Entity filter ("South")
        resp_south = self.orchestrator.run(
            "Generate a monthly sales report for South in 2026",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_south.status, "ok")
        self.assertTrue(any("South" in f for f in resp_south.report["filters_applied"]))

    def test_enforces_permissions_and_handles_no_data_errors_cleanly(self):
        # Permission denied
        blocked = self.orchestrator.run(
            "Generate a monthly sales report for 2026",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            report_approved=False,
        )
        self.assertEqual(blocked.answer_type, "report")
        self.assertEqual(blocked.status, "error")
        self.assertIn("permission", blocked.report["error_message"].lower())

        # Empty result set -> meaningful error
        empty = self.orchestrator.run(
            "Generate a monthly sales report for 2099",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(empty.answer_type, "report")
        self.assertEqual(empty.report["status"], "no_data")
        self.assertIn("0 matching rows", empty.report["error_message"])


if __name__ == "__main__":
    unittest.main()
