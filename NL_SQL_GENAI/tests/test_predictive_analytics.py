import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents import (
    AgentOrchestrator,
    INTENT_FORECAST,
    INTENT_SQL_EXPLANATION,
)
from agents.predictive_agent import parse_forecast_horizon
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore


class PredictiveAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "forecast_test.db"
        self.mem_path = Path(self.tmpdir.name) / "forecast_mem.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE sales_history (
                    sale_date TEXT NOT NULL,
                    sales REAL NOT NULL
                );
                INSERT INTO sales_history VALUES
                    ('2026-01-15', 1000.0),
                    ('2026-02-15', 1200.0),
                    ('2026-03-15', 1420.0),
                    ('2026-04-15', 1610.0),
                    ('2026-05-15', 1830.0),
                    ('2026-06-15', 2050.0);

                CREATE TABLE tiny_demand (
                    period TEXT NOT NULL,
                    demand INTEGER NOT NULL
                );
                INSERT INTO tiny_demand VALUES
                    ('2026-01', 50),
                    ('2026-02', 55);

                CREATE TABLE oscillating_revenue (
                    month TEXT NOT NULL,
                    revenue REAL NOT NULL
                );
                INSERT INTO oscillating_revenue VALUES
                    ('2025-01', 1000), ('2025-02', 1300), ('2025-03', 1050), ('2025-04', 1350),
                    ('2025-05', 1080), ('2025-06', 1380), ('2025-07', 1100), ('2025-08', 1400),
                    ('2025-09', 1120), ('2025-10', 1420), ('2025-11', 1140), ('2025-12', 1440),
                    ('2026-01', 1160), ('2026-02', 1460);

                CREATE TABLE static_catalog (
                    product_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    price REAL NOT NULL
                );
                INSERT INTO static_catalog VALUES (1, 'Laptop', 1200.0);

                CREATE TABLE flat_inventory (
                    period TEXT NOT NULL,
                    inventory REAL NOT NULL
                );
                INSERT INTO flat_inventory VALUES
                    ('2026-01', 200.0),
                    ('2026-02', 205.0),
                    ('2026-03', 198.0),
                    ('2026-04', 202.0);

                CREATE TABLE year_only_log (
                    year INTEGER NOT NULL,
                    label TEXT NOT NULL
                );
                INSERT INTO year_only_log VALUES (2022, 'a'), (2023, 'b'), (2024, 'c'), (2025, 'd');
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.store = ConversationStore(db_path=self.mem_path)
        self.memory_mgr = ConversationMemoryManager(store=self.store)
        self.conn_key = f"sqlite:{self.db_path}"
        self.orchestrator = AgentOrchestrator()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_parses_natural_language_prediction_horizons(self):
        self.assertEqual(parse_forecast_horizon("Predict the next three months of sales"), (3, "month"))
        self.assertEqual(parse_forecast_horizon("Forecast next 6 weeks of demand"), (6, "week"))
        self.assertEqual(parse_forecast_horizon("Project next 2 quarters revenue"), (2, "quarter"))
        self.assertEqual(parse_forecast_horizon("Forecast sales 4 quarters ahead"), (4, "quarter"))
        self.assertEqual(parse_forecast_horizon("Predict next fifteen days of orders"), (15, "day"))
        self.assertEqual(parse_forecast_horizon("Estimate for the next 2 years"), (2, "year"))

    def test_predicts_next_three_months_sales_and_supports_follow_up(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        resp = self.orchestrator.run(
            "Predict the next three months of sales based on historical sales data.",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )

        self.assertEqual(resp.intent, INTENT_FORECAST)
        self.assertEqual(resp.answer_type, "forecast")
        self.assertEqual(resp.status, "ok")
        self.assertIsNotNone(resp.forecast)

        fc = resp.forecast
        self.assertEqual(fc["target_table"], "sales_history")
        self.assertEqual(fc["metric_column"], "sales")
        self.assertEqual(fc["horizon"], 3)
        self.assertEqual(fc["method"], "exponential_smoothing")
        self.assertEqual(len(fc["historical"]), 6)
        self.assertEqual(len(fc["forecasts"]), 3)
        self.assertEqual([p["period"] for p in fc["forecasts"]], ["2026-07", "2026-08", "2026-09"])
        for pt in fc["forecasts"]:
            self.assertLessEqual(pt["lower_95"], pt["predicted"])
            self.assertLessEqual(pt["predicted"], pt["upper_95"])
        self.assertEqual(len(fc["combined_series"]), 9)
        self.assertTrue(fc["assumptions"])
        self.assertTrue(fc["limitations"])
        self.assertIn("not guaranteed future outcomes", fc["disclaimer"])

        # Conversational follow-up about the generated forecast
        follow = self.orchestrator.run(
            "Explain the forecast and its uncertainty",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(follow.intent, INTENT_SQL_EXPLANATION)
        self.assertEqual(follow.answer_type, "text")
        self.assertIn("exponential_smoothing", follow.text_response)
        self.assertIn("2026-07", follow.text_response)

        # Natural conversational questions about assumptions, limitations, and method selection
        follow_assump = self.orchestrator.run(
            "What are the assumptions and limitations?",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(follow_assump.intent, INTENT_SQL_EXPLANATION)
        self.assertIn("Assumptions:", follow_assump.text_response)
        self.assertIn("Limitations & uncertainty:", follow_assump.text_response)

        follow_method = self.orchestrator.run(
            "Why did you choose exponential smoothing?",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(follow_method.intent, INTENT_SQL_EXPLANATION)
        self.assertIn("Method rationale:", follow_method.text_response)

    def test_selects_arima_ar1_for_autocorrelated_series_and_moving_average_for_short_series(self):
        # Longer autocorrelated oscillating series -> arima_ar1
        resp_ar = self.orchestrator.run(
            "Forecast next 2 months of revenue from oscillating_revenue",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_ar.status, "ok")
        self.assertEqual(resp_ar.forecast["method"], "arima_ar1")
        self.assertEqual(len(resp_ar.forecast["forecasts"]), 2)

        # Short flat series -> moving_average
        resp_ma = self.orchestrator.run(
            "Predict next 2 months of inventory from flat_inventory",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_ma.status, "ok")
        self.assertEqual(resp_ma.forecast["method"], "moving_average")
        self.assertEqual(len(resp_ma.forecast["forecasts"]), 2)

    def test_supports_quarterly_granularity_and_horizon_uncertainty_note(self):
        resp_q = self.orchestrator.run(
            "Forecast next 3 quarters of sales from sales_history",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        # sales_history spans only 2 quarters (2026-Q1, 2026-Q2), so quarterly aggregation detects insufficient_data
        self.assertEqual(resp_q.forecast["granularity"], "quarter")
        self.assertEqual(resp_q.forecast["status"], "insufficient_data")

        # Long horizon exceeding observed history adds extrapolation limitation
        resp_long = self.orchestrator.run(
            "Forecast next 10 months of sales from sales_history",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_long.status, "ok")
        self.assertTrue(
            any("exceeds observed history" in lim for lim in resp_long.forecast["limitations"])
        )

    def test_detects_insufficient_or_unsuitable_historical_data(self):
        # Too few observations (2 rows < min 4)
        resp_short = self.orchestrator.run(
            "Predict the next 3 months of demand from tiny_demand",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_short.answer_type, "forecast")
        self.assertEqual(resp_short.forecast["status"], "insufficient_data")
        self.assertEqual(len(resp_short.forecast["forecasts"]), 0)
        self.assertIn("insufficient", resp_short.text_response.lower())

        # Table with no time column -> unsuitable
        resp_notime = self.orchestrator.run(
            "Predict the next 3 months of price from static_catalog",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_notime.forecast["status"], "insufficient_data")
        self.assertIn("time-based column", resp_notime.text_response.lower())

        # Table with only a numeric time column and no metric column -> unsuitable
        resp_nometric = self.orchestrator.run(
            "Predict the next 3 years from year_only_log",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_nometric.forecast["status"], "insufficient_data")
        self.assertIn("numerical target column", resp_nometric.text_response.lower())


if __name__ == "__main__":
    unittest.main()
