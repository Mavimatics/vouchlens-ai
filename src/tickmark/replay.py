"""Show a saved evaluation run in the app, without calling a model.

Synthetic engagements are rebuilt from their seed, so a recording only needs its findings and
call log. Each finding is checked again against the rebuilt documents before it is shown.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .documents import Library
from .models import Finding, Policy, read_ledger
from .store import Store
from .verify import describe, verify

RECORDED = Path(__file__).parent / "recorded"


def recordings(folder: Path = RECORDED) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))] if folder.exists() else []


def load_recording(store: Store, engagement: str, folder: Path, record: dict) -> str:
    """Add a recorded run to an engagement; refuse it if it no longer fits the documents."""
    meta, calls = record["meta"], record["calls"]
    run = f"recorded-{meta['model'] or meta['engine']}-{engagement}"
    if store.one("select 1 from runs where id=?", run):
        return run
    ledger = {x.line_id: x for x in read_ledger(folder / "ledger.csv")}
    library = Library(folder / "documents")
    library.preload()
    policy = Policy.model_validate_json((folder / "policy.json").read_text())
    findings = [Finding(**f) for f in record["findings"]]
    if {f.line_id for f in findings} != set(ledger):
        raise ValueError("the recording is for a different ledger")
    for f in findings:
        if problems := verify(f, ledger[f.line_id], ledger, library, policy):
            raise ValueError(f"recorded finding {f.line_id} does not fit these documents: {'; '.join(problems)}")
        f.checks = describe(f)
    end = datetime.fromisoformat(meta["at"]).timestamp()
    start = min((c["at"] for c in calls), default=end)
    store.add(
        "runs",
        id=run,
        engagement=engagement,
        engine=meta["engine"],
        model=meta["model"] or "",
        status="finished",
        total=len(findings),
        budget_usd=0,
        started=start,
        finished=max(end, start),
    )
    for f in findings:
        store.add("findings", run=run, line_id=f.line_id, body=f.model_dump_json())
    for c in calls:
        store.add("calls", run=run, at=c["at"], body=json.dumps(c))
    return run
