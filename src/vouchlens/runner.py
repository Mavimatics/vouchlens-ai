"""Run an engine over an engagement folder."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .agent import MODEL, AgentEngine
from .documents import Library
from .meter import Meter
from .models import Finding, Policy, RateTable, read_ledger
from .providers import RunAborted
from .rules import RulesEngine
from .verify import describe, verify

ENGINES = ("rules", "agent")


def run(
    folder: Path,
    engine: str,
    *,
    budget_usd: float = 5.0,
    model: str = MODEL,
    effort: str = "medium",
    workers: int = 4,
    client=None,
    on_finding: Callable[[Finding], None] | None = None,
    on_call: Callable[[dict], None] | None = None,
) -> tuple[list[Finding], Meter]:
    ledger = read_ledger(folder / "ledger.csv")
    by_id = {x.line_id: x for x in ledger}
    library = Library(folder / "documents")
    rates = RateTable.read(folder / "fx_rates.csv")
    policy = Policy.model_validate_json((folder / "policy.json").read_text())
    meter = Meter(budget_usd, on_call)
    if engine == "rules":
        eng = RulesEngine(ledger, library, rates, policy)
    elif engine == "agent":
        library.preload()
        eng = AgentEngine(
            ledger,
            library,
            rates,
            policy,
            meter=meter,
            client=client,
            model=model,
            effort=effort,
            cache_dir=folder / ".cards",
            workers=workers,
        )
    else:
        raise ValueError(f"unknown engine {engine}")

    findings = {}
    pool = ThreadPoolExecutor(workers)
    try:
        for job in as_completed([pool.submit(eng.vouch, line) for line in ledger]):
            f = job.result()
            problems = verify(f, by_id[f.line_id], by_id, library, policy)
            # Whatever the engine, nothing that fails its checks is ever shown as cleared.
            if problems and f.verdict == "supported":
                f.verdict = "needs_review"
                f.rationale += " Automatic checks failed: " + "; ".join(problems) + "."
            f.checks = describe(f)
            findings[f.line_id] = f
            if on_finding:
                on_finding(f)
    except RunAborted:
        pool.shutdown(cancel_futures=True)
        raise
    finally:
        pool.shutdown()
    return [findings[x.line_id] for x in ledger], meter
