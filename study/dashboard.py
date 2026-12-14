"""Render the saved study summary as an offline, interactive results page."""
import json
import csv
from pathlib import Path
import sys


def build(folder):
    root = Path(folder)
    config = json.loads((root/"manifest.json").read_text())
    with (root/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    page = Path(__file__).with_name("dashboard.html").read_text()
    payload = json.dumps(dict(config=config, rows=rows)).replace("</","<\\/")
    (root/"index.html").write_text(page.replace("/*TABLE*/",payload), encoding="utf-8")


if __name__ == "__main__":
    build(sys.argv[1])
