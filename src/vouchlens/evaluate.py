"""Score findings against the answer key."""

from __future__ import annotations

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

from .models import Finding, Truth


def read_truth(path: Path) -> dict[str, Truth]:
    return {t["line_id"]: Truth(**t) for t in json.loads(path.read_text())}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a proportion; behaves sensibly at 0% and 100%, unlike the textbook one."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(max(0.0, (mid - half) / d), 4), round(min(1.0, (mid + half) / d), 4)


def ratio(k: int, n: int) -> dict:
    return dict(k=k, n=n, value=round(k / n, 4) if n else None, ci95=wilson(k, n))


def score(findings: list[Finding], truth: dict[str, Truth]) -> dict:
    """The four numbers that matter, then a breakdown by scenario.

    "Flagged" is anything not cleared, so abstaining (needs_review) counts as catching an
    error but also as a false alarm on a good line. An engine cannot win by abstaining.
    """
    pairs = [(f, truth[f.line_id]) for f in findings if f.line_id in truth]
    bad = [(f, t) for f, t in pairs if t.verdict == "exception"]
    good = [(f, t) for f, t in pairs if t.verdict == "supported"]
    caught = [(f, t) for f, t in bad if f.verdict != "supported"]
    named = [(f, t) for f, t in bad if f.exception_type == t.exception_type]
    alarms = [(f, t) for f, t in good if f.verdict != "supported"]
    cited = [(f, t) for f, t in pairs if t.doc_ids]
    right_docs = [(f, t) for f, t in cited if {e.doc_id for e in f.evidence} == set(t.doc_ids)]
    by = defaultdict(lambda: [0, 0])
    for f, t in pairs:
        ok = f.verdict == t.verdict and f.exception_type == t.exception_type
        by[t.scenario][0] += ok
        by[t.scenario][1] += 1
    return dict(
        lines=len(pairs),
        errors_caught=ratio(len(caught), len(bad)),
        errors_named_correctly=ratio(len(named), len(bad)),
        false_alarms=ratio(len(alarms), len(good)),
        right_documents_cited=ratio(len(right_docs), len(cited)),
        sent_to_human_undecided=sum(f.verdict == "needs_review" for f, _ in pairs),
        citation_differences=[
            dict(line=f.line_id, scenario=t.scenario, cited=sorted({e.doc_id for e in f.evidence}), truth=t.doc_ids)
            for f, t in cited
            if {e.doc_id for e in f.evidence} != set(t.doc_ids)
        ],
        cost_usd=round(sum(f.cost_usd for f, _ in pairs), 4),
        seconds_per_line=round(sum(f.seconds for f, _ in pairs) / max(1, len(pairs)), 3),
        by_scenario={k: dict(correct=v[0], total=v[1]) for k, v in sorted(by.items())},
        misses=[
            dict(
                line=f.line_id,
                scenario=t.scenario,
                said=f.exception_type or f.verdict,
                truth=t.exception_type or t.verdict,
            )
            for f, t in pairs
            if (f.verdict, f.exception_type) != (t.verdict, t.exception_type)
        ],
    )
