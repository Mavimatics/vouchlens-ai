"""Command line: vouchlens demo | serve | site | generate | evaluate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .agent import MODEL
from .evaluate import read_truth, score
from .meter import PRICES
from .providers import RunAborted
from .replay import load_recording, recordings
from .runner import ENGINES, run
from .synth import generate

# Rules and prompts may be tuned on "dev" only. The other two are for scoring.
SETS = {"dev": dict(seed=1), "familiar": dict(seed=2), "unseen": dict(seed=3, unseen=True)}


def pct(r: dict) -> str:
    if r["value"] is None:
        return "n/a"
    lo, hi = r["ci95"]
    return f"{r['value']:6.1%}  ({r['k']}/{r['n']}, 95% CI {lo:.0%} to {hi:.0%})"


def evaluate(a) -> int:
    for name in a.set:
        folder = a.data / "benchmark" / (name if a.scale == 1 else f"{name}-x{a.scale:g}")
        facts = generate(folder, scale=a.scale, **SETS[name])
        print(f"\n{a.engine} on '{name}': {facts['lines']} ledger lines, {facts['documents']} documents")
        cards = len(list((folder / ".cards").glob("*.json"))) if (folder / ".cards").exists() else 0
        done, t = [], time.time()

        def tick(f, done=done, total=facts["lines"]):
            done.append(f)
            print(f"\r  {len(done)}/{total}", end="", file=sys.stderr, flush=True)

        try:
            findings, meter = run(
                folder,
                a.engine,
                budget_usd=a.budget,
                model=a.model,
                effort=a.effort,
                workers=a.workers,
                on_finding=tick,
            )
        except RunAborted as e:
            print(f"\nStopped: {e}", file=sys.stderr)
            return 1
        print(file=sys.stderr)
        s = score(findings, read_truth(folder / "truth.json"))
        s["cost_usd"] = round(meter.spent, 4)  # includes indexing, which per-line costs leave out
        print(f"  errors caught           {pct(s['errors_caught'])}")
        print(f"  errors named correctly  {pct(s['errors_named_correctly'])}")
        print(f"  false alarms            {pct(s['false_alarms'])}")
        print(f"  right documents cited   {pct(s['right_documents_cited'])}")
        print(f"  undecided               {s['sent_to_human_undecided']}")
        print(f"  cost                    ${s['cost_usd']:.2f}, {time.time() - t:.0f}s in all")
        if a.engine == "agent" and meter.spent >= a.budget:
            print("  NOTE: the budget ran out, so some lines were not examined. These are not final scores.")
        meta = dict(
            engine=a.engine,
            set=name,
            scale=a.scale,
            vouchlens=__version__,
            model=a.model if a.engine == "agent" else None,
            effort=a.effort if a.engine == "agent" else None,
            at=datetime.now(UTC).isoformat(timespec="seconds"),
            budget_reached=meter.spent >= a.budget,
            cards_reused_from_cache=cards,
        )
        a.results.mkdir(parents=True, exist_ok=True)
        out = (
            a.results
            / f"{a.engine if a.engine == 'rules' else a.model}-{name}{'' if a.scale == 1 else f'-x{a.scale:g}'}.json"
        )
        out.write_text(json.dumps(meta | s, indent=1) + "\n")
        # The whole run too, so a surprising score can be explained, or the run shown, without paying again.
        saved = a.data / "runs" / out.name
        saved.parent.mkdir(parents=True, exist_ok=True)
        record = dict(
            meta=meta, findings=[f.model_dump(mode="json") for f in findings], calls=[asdict(c) for c in meter.calls]
        )
        saved.write_text(json.dumps(record, indent=1) + "\n")
        print(f"  saved                   {out}")
    return 0


def load_demo(store, data: Path, recorded: list[dict] | None = None) -> None:
    """Three synthetic engagements. The newest is listed first, so the recorded one opens by default."""
    for name, scale, label in (
        ("familiar", 1, "Northgate Instruments, FY2025"),
        ("unseen", 1, "Northgate Instruments, FY2025, new suppliers"),
        ("unseen", 0.1, "Northgate Instruments, FY2025, recorded test"),
    ):
        eid = f"demo-{name}" + ("" if scale == 1 else f"-x{scale:g}")
        folder = data / "engagements" / eid
        if not store.one("select 1 from engagements where id=?", eid):
            generate(folder, scale=scale, **SETS[name])
            store.add("engagements", id=eid, name=label, folder=eid, created=time.time())
        for r in recordings() if recorded is None else recorded:
            if (r["meta"]["set"], r["meta"]["scale"]) == (name, scale):
                load_recording(store, eid, folder, r)


def serve(a) -> int:
    import uvicorn

    from .api import create_app

    app = create_app(a.data)
    if a.command == "demo":
        load_demo(app.state.store, a.data)
    print(f"VouchLens AI is at http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vouchlens", description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    sub = p.add_subparsers(dest="command", required=True)
    for name, about in (
        ("demo", "serve synthetic data and a recorded agent run"),
        ("serve", "serve the app"),
    ):
        c = sub.add_parser(name, help=about)
        c.add_argument("--host", default="127.0.0.1")
        c.add_argument("--port", type=int, default=8000)
    c = sub.add_parser("site", help="write the recorded demo as plain files for static hosting")
    c.add_argument("out", type=Path)
    c.add_argument("--code", default="", help="address of the source code, linked from the page")
    c = sub.add_parser("generate", help="write a synthetic engagement folder")
    c.add_argument("out", type=Path)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--scale", type=float, default=1.0)
    c.add_argument("--unseen", action="store_true")
    c = sub.add_parser("evaluate", help="score an engine against the answer key")
    c.add_argument("--engine", choices=ENGINES, required=True)
    c.add_argument("--set", choices=SETS, nargs="+", default=["familiar", "unseen"])
    c.add_argument("--scale", type=float, default=1.0, help="0.1 gives a cheap trial with every scenario once")
    c.add_argument("--budget", type=float, default=5.0, help="hard cap in USD for each set")
    c.add_argument("--model", choices=PRICES, default=MODEL)
    c.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args(argv)
    if a.command == "site":
        from .site import build

        print(f"Wrote {a.out} with {build(a.out, a.code)} document pages")
        return 0
    if a.command == "generate":
        print(generate(a.out, a.seed, a.scale, a.unseen))
        return 0
    return evaluate(a) if a.command == "evaluate" else serve(a)


if __name__ == "__main__":
    raise SystemExit(main())
