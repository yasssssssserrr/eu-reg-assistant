"""Atomic JSONL read/write helpers for human verification and judge calibration labeling."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON objects line by line from a JSONL file."""
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def save_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write JSONL atomically via a temp file + os.replace so interrupted writes never corrupt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def load_provision_lookup(chunks_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Map (provision_id, language) -> citation/text/url from parsed structural chunks JSONL."""
    if not chunks_path.exists():
        return {}
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    for row in load_jsonl(chunks_path):
        pid = str(row.get("provision_id", ""))
        lang = str(row.get("language", ""))
        if pid and lang:
            lookup[(pid, lang)] = {
                "citation_label": str(row.get("citation_label", pid)),
                "source_act": str(row.get("source_act", "")),
                "version_date": str(row.get("version_date", "")),
                "eurlex_url": str(row.get("eurlex_url", "")),
                "text": str(row.get("text", "")),
            }
    return lookup
