"""SQLite storage. Findings are written once; human decisions are an append-only log beside them."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
create table if not exists engagements(id text primary key, name text, folder text, created real);
create table if not exists runs(id text primary key, engagement text, engine text, model text, status text,
  error text default '', total integer, budget_usd real, started real, finished real);
create table if not exists findings(run text, line_id text, body text, primary key(run, line_id));
create table if not exists calls(run text, at real, body text);
create table if not exists reviews(id integer primary key, run text, line_id text, decision text, verdict text,
  exception_type text, reviewer text, note text, at real);
create index if not exists calls_run on calls(run);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("pragma journal_mode=wal")
            self._db.executescript(SCHEMA)
            # A run cannot survive a restart, so do not leave it looking alive.
            self._db.execute(
                "update runs set status='failed', error='The server restarted during this run.', "
                "finished=? where status in ('queued','running')",
                (time.time(),),
            )

    def all(self, sql: str, *args) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    def one(self, sql: str, *args) -> dict | None:
        rows = self.all(sql, *args)
        return rows[0] if rows else None

    def add(self, table: str, **row) -> None:
        cols = ",".join(row)
        self.all(f"insert into {table}({cols}) values({','.join('?' * len(row))})", *row.values())

    def update_run(self, run: str, **row) -> None:
        self.all(f"update runs set {','.join(f'{k}=?' for k in row)} where id=?", *row.values(), run)

    def findings(self, run: str) -> dict[str, dict]:
        rows = self.all("select line_id, body from findings where run=?", run)
        return {r["line_id"]: json.loads(r["body"]) for r in rows}

    def calls(self, run: str | None = None) -> list[dict]:
        rows = self.all("select body from calls where run=?", run) if run else self.all("select body from calls")
        return [json.loads(r["body"]) for r in rows]

    def reviews(self, run: str) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for r in self.all("select * from reviews where run=? order by id", run):
            out.setdefault(r["line_id"], []).append(r)
        return out
