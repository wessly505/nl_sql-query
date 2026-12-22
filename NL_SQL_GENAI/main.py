import argparse
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from database.setup_db import setup_database

PROJECT_ROOT = Path(__file__).resolve().parent
APP_URL = "http://127.0.0.1:8501"


def find_chrome():
    candidates = [
        os.environ.get("PROGRAMFILES"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("LOCALAPPDATA"),
    ]
    for base in candidates:
        if base:
            chrome = Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"
            if chrome.exists():
                return str(chrome)
    return None


def open_app_in_browser():
    time.sleep(1)
    for _ in range(30):
        try:
            urllib.request.urlopen(APP_URL, timeout=1).close()
            break
        except Exception:
            time.sleep(0.5)

    chrome = find_chrome()
    if chrome:
        subprocess.Popen([chrome, APP_URL])
    else:
        webbrowser.open_new_tab(APP_URL)


def main():

    parser = argparse.ArgumentParser(
        description="Natural Language to SQL Generator"
    )

    parser.add_argument(
        "mode",
        choices=[
            "setup",
            "setup-mysql",
            "train",
            "evaluate",
            "app"
        ],
        help=(
            "Choose SQLite setup, MySQL demo setup, training, evaluation, or app."
        )
    )

    args = parser.parse_args()

    if args.mode == "setup":

        setup_database()

    elif args.mode == "setup-mysql":

        from database.mysql_db import setup_demo_products

        setup_demo_products()

    elif args.mode == "train":

        from training.train import train

        train(regenerate_data=True)

    elif args.mode == "evaluate":

        from evaluation.evaluate import evaluate

        evaluate()

    elif args.mode == "app":

        threading.Thread(target=open_app_in_browser, daemon=True).start()
        subprocess.run([
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app" / "app.py"),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            "--browser.gatherUsageStats=false"
        ], check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()