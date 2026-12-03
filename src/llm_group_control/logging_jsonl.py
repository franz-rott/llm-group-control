"""JSONL episode logs.

One file per episode. While an episode runs it is written to <id>.partial.jsonl; only a
complete episode (last record type 'episode_end') is renamed to <id>.jsonl. Resume skips
complete files; partial ones are moved to _aborted/ and rerun. Secret values are redacted before writing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterator


class EpisodeLogger:
    def __init__(self, run_dir: Path, episode_id: str, secrets: list[str] | None = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.final_path = self.run_dir / f"{episode_id}.jsonl"
        self.partial_path = self.run_dir / f"{episode_id}.partial.jsonl"
        self._secrets = [s for s in (secrets or []) if s]
        if self.partial_path.exists():
            self._archive_partial()
        self._fh = self.partial_path.open("w", encoding="utf-8", newline="\n")
        self._seq = 0

    def log(self, type_: str, **fields: Any) -> None:
        self._seq += 1
        rec = {"seq": self._seq, "t": round(time.time(), 3), "type": type_, **fields}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        for s in self._secrets:
            if s in line:
                line = line.replace(s, "[REDACTED]")
        self._fh.write(line + "\n")
        self._fh.flush()

    def finish(self) -> Path:
        self._fh.close()
        self.partial_path.replace(self.final_path)
        return self.final_path

    def _archive_partial(self) -> None:
        """Move an incomplete log to _aborted/ (kept for inspection and cost accounting)."""
        dest = self.run_dir / "_aborted"
        dest.mkdir(exist_ok=True)
        self.partial_path.replace(dest / f"{self.final_path.stem}.{int(time.time() * 1000)}.jsonl")

    def abort(self) -> None:
        """Close without marking complete; the partial log is archived, never resumed."""
        if not self._fh.closed:
            self._fh.close()
        if self.partial_path.exists():
            self._archive_partial()


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    recs = read_jsonl(path)
    return bool(recs) and recs[-1]["type"] == "episode_end"


def iter_episodes(run_dir: Path) -> Iterator[tuple[Path, list[dict]]]:
    for p in sorted(Path(run_dir).glob("*.jsonl")):
        if p.name.endswith(".partial.jsonl") or p.name.startswith("_"):
            continue
        recs = read_jsonl(p)
        if recs and recs[-1]["type"] == "episode_end":
            yield p, recs


def sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def append_record(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
