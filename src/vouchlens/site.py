"""Write the recorded demo as plain files, so it can be hosted anywhere without a server.

The page is the same one the app serves. It reads its data from saved.js instead of the API.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from .api import create_app
from .cli import SETS
from .documents import page_png
from .replay import load_recording, recordings
from .runner import run
from .synth import generate

WEB = Path(__file__).parent / "web" / "index.html"
ABOUT = "A recorded run of an AI agent that checks company expenses against invoices and shows its evidence."


def build(out: Path, code: str = "") -> int:
    """Write the site into `out`, which must be new or empty. Returns the number of page images."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    record = recordings()[0]
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        folder = data / "engagements" / "demo"
        generate(folder, scale=record["meta"]["scale"], **SETS[record["meta"]["set"]])
        app = create_app(data, read_only=True)
        store, views = app.state.store, app.state.views
        store.add("engagements", id="demo", name="Northgate Instruments, FY2025", folder="demo", created=time.time())
        agent = load_recording(store, "demo", folder, record)
        started = time.time()
        findings, _ = run(folder, "rules")
        store.add(
            "runs",
            id="recorded-rules",
            engagement="demo",
            engine="rules",
            model="",
            status="finished",
            total=len(findings),
            budget_usd=0,
            started=started,
            finished=time.time(),
        )
        for f in findings:
            store.add("findings", run="recorded-rules", line_id=f.line_id, body=f.model_dump_json())

        engagements = views.engagements()
        engagements[0]["runs"].sort(key=lambda r: r["id"] != agent)  # the agent's run opens first
        runs = {r["id"]: views.run(r["id"]) for r in engagements[0]["runs"]}
        (out / "pages").mkdir(parents=True)
        for rid in runs:
            (out / f"{rid}.csv").write_bytes(views.export(rid).body)
        shown = {
            (e["doc_id"], e["page"])
            for r in runs.values()
            for x in r["lines"]
            for e in x["finding"]["evidence"]
            if e["located"] != "not_found" or e["doc_id"]
        }
        paths = {p.stem: p for p in (folder / "documents").iterdir()}
        for doc, page in shown:
            (out / "pages" / f"{doc}-{page}.png").write_bytes(page_png(paths[doc], page))
    saved = dict(health=dict(read_only=True, models={}), engagements=engagements, runs=runs, code=code)
    (out / "saved.js").write_text("window.SAVED = " + json.dumps(saved, ensure_ascii=True) + ";\n")
    html = WEB.read_text()
    html = html.replace("<title>", f'<meta name="description" content="{ABOUT}">\n<title>', 1)
    html = html.replace("<script>", '<script src="saved.js"></script>\n<script>', 1)
    (out / "index.html").write_text(html)
    return len(shown)
