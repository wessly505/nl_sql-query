import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import (
    AgentOrchestrator,
    INTENT_TEXT_TO_SQL,
    VoiceConfig,
    VoiceInteractionAgent,
    build_browser_tts_html,
)
from agents.voice_agent import compute_audio_fingerprint
from database.adapter import DatabaseAdapter


class VoiceInteractionTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "voice_test.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    amount REAL NOT NULL
                );
                INSERT INTO customers VALUES
                    (1, 'Ravi', 'Chennai'),
                    (2, 'Anu', 'Bangalore'),
                    (3, 'Karthik', 'Chennai');
                INSERT INTO orders VALUES
                    (101, 1, 500.0),
                    (102, 1, 700.0),
                    (103, 2, 900.0),
                    (104, 3, 200.0);
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.orchestrator = AgentOrchestrator()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_transcribes_speech_and_routes_through_existing_sql_pipeline(self):
        # Prompt 11 Example: "Show the top five customers by total orders."
        fake_wav = b"RIFF\x00\x00\x00\x00WAVEfmt "
        voice_agent = VoiceInteractionAgent(
            stt_callable=lambda audio, mime, cfg: "Show all customers from Chennai"
        )
        stt = voice_agent.transcribe(fake_wav, mime_type="audio/wav")

        self.assertEqual(stt.status, "ok")
        self.assertEqual(stt.text, "Show all customers from Chennai")
        self.assertEqual(stt.audio_hash, compute_audio_fingerprint(fake_wav))

        # User reviews / optionally edits recognized question before submission
        edited_question = stt.text
        resp = self.orchestrator.run(
            edited_question,
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp.intent, INTENT_TEXT_TO_SQL)
        self.assertTrue(resp.validation_passed)

        exec_res = self.orchestrator.execute_read(
            resp.sql,
            self.adapter,
            approved=True,
            response=resp,
            question=edited_question,
        )
        self.assertEqual(len(exec_res.rows), 2)
        self.assertTrue(exec_res.summary)

    def test_validates_audio_bounds_empty_input_and_missing_stt_engine(self):
        agent = VoiceInteractionAgent()

        empty_res = agent.transcribe(b"")
        self.assertEqual(empty_res.status, "empty")
        self.assertIn("no audio", empty_res.error_message.lower())

        big_res = agent.transcribe(
            b"0" * 2048,
            config=VoiceConfig(max_audio_bytes=1024),
        )
        self.assertEqual(big_res.status, "error")
        self.assertIn("exceeds", big_res.error_message.lower())

        with patch("agents.voice_agent.importlib.util.find_spec", return_value=None), \
             patch.dict("os.environ", {}, clear=True):
            unconfigured = agent.transcribe(b"RIFF\x00\x00\x00\x00WAVE", stt_config={})
        self.assertEqual(unconfigured.status, "error")
        self.assertIn("speech-to-text", unconfigured.error_message.lower())

    def test_builds_safe_browser_tts_html(self):
        self.assertEqual(build_browser_tts_html(""), "")
        html = build_browser_tts_html('Total sales: 65,000 for "Laptop"')
        self.assertIn("speechSynthesis", html)
        self.assertIn("SpeechSynthesisUtterance", html)
        self.assertIn("Total sales: 65,000", html)


if __name__ == "__main__":
    unittest.main()
