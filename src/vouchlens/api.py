"""HTTP API and review screen."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from statistics import quantiles
from types import SimpleNamespace
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, SecretStr, model_validator

from . import __version__
from .documents import SUFFIXES, Library, load_document, page_count, page_png
from .models import ExceptionType, Policy, RateTable, Verdict, read_ledger
from .providers import client_for
from .runner import run as run_engine
from .store import Store

log = logging.getLogger("vouchlens")
MODELS = {"anthropic": "claude-opus-5-6", "openai": "gpt-6.2-sol"}
MAX_FILE, MAX_FILES = 20 * 1024 * 1024, 500


class RunRequest(BaseModel):
    engine: Literal["rules", "agent"]
    budget_usd: float = Field(1.0, gt=0, le=50)
    provider: Literal["anthropic", "openai"] | None = None
    api_key: SecretStr | None = None

    @model_validator(mode="after")
    def agent_needs_a_key(self):
        """Runs started here are paid for by whoever starts them, never by the server's owner."""
        if self.engine == "agent":
            if not self.provider:
                raise ValueError("choose Claude or OpenAI")
            if not self.api_key or not re.fullmatch(r"[\x21-\x7e]{8,400}", self.api_key.get_secret_value()):
                raise ValueError("enter your own API key")
        return self


class Review(BaseModel):
    decision: Literal["agree", "override"]
    reviewer: str = Field(min_length=1, max_length=80)
    note: str = Field("", max_length=2000)
    verdict: Verdict | None = None
    exception_type: ExceptionType | None = None

    @model_validator(mode="after")
    def check(self):
        if self.decision == "override":
            if self.verdict not in ("supported", "exception"):
                raise ValueError("an override must settle on supported or exception")
            if (self.verdict == "exception") != (self.exception_type is not None):
                raise ValueError("an exception needs a type, and a supported line has none")
            if not self.note.strip():
                raise ValueError("an override needs a note saying why")
        return self


def call_stats(calls: list[dict]) -> dict:
    secs = [c["seconds"] for c in calls if not c["error"]]
    cut = quantiles(secs, n=20, method="inclusive") if len(secs) > 1 else secs * 19
    return dict(
        model_calls=len(calls),
        failed_calls=sum(bool(c["error"]) for c in calls),
        cost_usd=round(sum(c["cost_usd"] for c in calls), 4),
        input_tokens=sum(c["input_tokens"] + c["cache_read_tokens"] + c["cache_write_tokens"] for c in calls),
        cached_tokens=sum(c["cache_read_tokens"] for c in calls),
        output_tokens=sum(c["output_tokens"] for c in calls),
        call_seconds_p50=round(cut[9], 2) if cut else None,
        call_seconds_p95=round(cut[18], 2) if cut else None,
    )


def create_app(data: Path, read_only: bool | None = None) -> FastAPI:
    data = data.resolve()
    store = Store(data / "vouchlens.db")
    jobs = ThreadPoolExecutor(1)  # one run at a time keeps spending and rate limits predictable
    if read_only is None:
        read_only = os.environ.get("VOUCHLENS_READ_ONLY", "") == "1"
    app = FastAPI(title="VouchLens AI", version=__version__)
    app.state.store = store

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, e: RequestValidationError):
        # The default reply repeats the submitted values, which can include an API key.
        return JSONResponse({"detail": [dict(loc=x["loc"], msg=x["msg"], type=x["type"]) for x in e.errors()]}, 422)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            if read_only:
                return JSONResponse({"detail": "This is a read-only demo."}, 403)
            # Another website open in the same browser must not be able to start a paid run.
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-site request refused."}, 403)
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path != "/docs":  # the generated API docs load their viewer from a CDN
            r.headers["Content-Security-Policy"] = (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:"
            )
        return r

    def engagement(eid: str) -> dict:
        e = store.one("select * from engagements where id=?", eid)
        if not e:
            raise HTTPException(404, "No such engagement")
        return e

    def get_run(rid: str) -> dict:
        r = store.one("select * from runs where id=?", rid)
        if not r:
            raise HTTPException(404, "No such run")
        return r

    def folder(e: dict) -> Path:
        return data / "engagements" / e["folder"]

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "web" / "index.html")

    @app.get("/api/health")
    def health():
        store.one("select 1 as ok")
        return dict(status="ok", version=__version__, read_only=read_only, models=MODELS)

    @app.get("/api/engagements")
    def engagements():
        out = store.all("select id, name, created from engagements order by created desc, id")
        for e in out:
            e["runs"] = store.all(
                "select id, engine, model, status, error, total, started, finished from runs "
                "where engagement=? order by started desc",
                e["id"],
            )
        return out

    @app.post("/api/engagements", status_code=201)
    def create(
        name: Annotated[str, Form(min_length=1, max_length=120)],
        entity: Annotated[str, Form(min_length=1, max_length=200)],
        period_start: Annotated[date, Form()],
        period_end: Annotated[date, Form()],
        ledger: Annotated[UploadFile, File()],
        fx_rates: Annotated[UploadFile, File()],
        documents: Annotated[list[UploadFile], File()],
    ):
        if period_end < period_start:
            raise HTTPException(422, "The period ends before it starts")
        if len(documents) > MAX_FILES:
            raise HTTPException(413, f"At most {MAX_FILES} documents")
        eid = uuid.uuid4().hex[:12]
        root = data / "engagements" / eid
        (root / "documents").mkdir(parents=True)

        def save(up: UploadFile, to: Path):
            body = up.file.read(MAX_FILE + 1)
            if len(body) > MAX_FILE:
                raise HTTPException(413, f"{up.filename} is over 20 MB")
            to.write_bytes(body)

        try:
            save(ledger, root / "ledger.csv")
            save(fx_rates, root / "fx_rates.csv")
            seen = set()
            for d in documents:
                raw = Path(d.filename or "")
                stem = re.sub(r"[^A-Za-z0-9_-]+", "-", raw.stem).strip("-")[:80]
                if raw.suffix.lower() not in SUFFIXES or not stem:
                    raise HTTPException(422, f"{d.filename}: use PDF, PNG or JPEG files with a plain name")
                if stem in seen:
                    raise HTTPException(422, f"Two documents are both called {stem}")
                seen.add(stem)
                to = root / "documents" / (stem + raw.suffix.lower())
                save(d, to)
                try:
                    load_document(to)
                except Exception as e:
                    raise HTTPException(422, f"{d.filename} could not be read as a document") from e
            policy = Policy(entity=entity, period_start=period_start, period_end=period_end)
            (root / "policy.json").write_text(policy.model_dump_json(indent=2))
            try:
                read_ledger(root / "ledger.csv")
                RateTable.read(root / "fx_rates.csv")
            except (ValueError, KeyError) as e:
                raise HTTPException(422, f"The ledger or rate table could not be read: {e}") from e
        except HTTPException:
            shutil.rmtree(root)
            raise
        store.add("engagements", id=eid, name=name, folder=eid, created=time.time())
        return dict(id=eid, name=name)

    def execute(rid: str, root: Path, req: RunRequest):
        store.update_run(rid, status="running", started=time.time())
        client = None
        key = req.api_key.get_secret_value() if req.engine == "agent" else ""
        try:
            kw = {}
            if req.engine == "agent":
                client = client_for(MODELS[req.provider], key)
                kw = dict(model=MODELS[req.provider], client=client)
            run_engine(
                root,
                req.engine,
                budget_usd=req.budget_usd,
                **kw,
                on_finding=lambda f: store.add("findings", run=rid, line_id=f.line_id, body=f.model_dump_json()),
                on_call=lambda c: store.add("calls", run=rid, at=c["at"], body=json.dumps(c)),
            )
            store.update_run(rid, status="finished", finished=time.time())
        except Exception as e:
            error = str(e).replace(key, "[key]") if key else str(e)
            # No traceback for agent runs: it would include the provider's own message.
            log.error("run %s failed: %s", rid, error, exc_info=not key)
            store.update_run(rid, status="failed", error=error[:500], finished=time.time())
        finally:
            if client:
                client.close()

    @app.post("/api/engagements/{eid}/runs", status_code=202)
    def start(eid: str, req: RunRequest):
        root = folder(engagement(eid))
        rid = uuid.uuid4().hex[:12]
        store.add(
            "runs",
            id=rid,
            engagement=eid,
            engine=req.engine,
            model=MODELS[req.provider] if req.engine == "agent" else "",
            status="queued",
            total=len(read_ledger(root / "ledger.csv")),
            budget_usd=req.budget_usd,
            started=time.time(),
        )
        jobs.submit(execute, rid, root, req)
        return dict(id=rid)

    @app.get("/api/runs/{rid}")
    def show(rid: str):
        r = get_run(rid)
        e = engagement(r["engagement"])
        findings, reviews = store.findings(rid), store.reviews(rid)
        lines = [
            dict(line=x.model_dump(mode="json"), finding=findings.get(x.line_id), reviews=reviews.get(x.line_id, []))
            for x in read_ledger(folder(e) / "ledger.csv")
        ]
        r["seconds"] = round((r["finished"] or time.time()) - r["started"], 1)
        return dict(
            run=r, engagement=dict(id=e["id"], name=e["name"]), lines=lines, metrics=call_stats(store.calls(rid))
        )

    @app.post("/api/runs/{rid}/findings/{line_id}/reviews", status_code=201)
    def review(rid: str, line_id: str, body: Review):
        get_run(rid)
        if line_id not in store.findings(rid):
            raise HTTPException(404, "No finding for that line")
        store.add("reviews", run=rid, line_id=line_id, at=time.time(), **body.model_dump())
        return store.reviews(rid)[line_id]

    @app.get("/api/runs/{rid}/export.csv")
    def export(rid: str):
        d = show(rid)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(
            [
                "line_id",
                "supplier",
                "reference",
                "amount_gbp",
                "proposed",
                "exception_type",
                "rationale",
                "documents",
                "review",
                "final",
                "final_exception_type",
                "reviewer",
                "note",
            ]
        )
        for x in d["lines"]:
            ln, f, last = x["line"], x["finding"] or {}, (x["reviews"] or [None])[-1]
            # Nothing is final until a person has decided it.
            agreed = last and last["decision"] == "agree"
            final = (
                (f.get("verdict"), f.get("exception_type"))
                if agreed
                else ((last["verdict"], last["exception_type"]) if last else ("", ""))
            )
            w.writerow(
                [
                    _cell(v)
                    for v in (
                        ln["line_id"],
                        ln["supplier"],
                        ln["reference"],
                        ln["amount_gbp"],
                        f.get("verdict", ""),
                        f.get("exception_type") or "",
                        f.get("rationale", ""),
                        " ".join(sorted({e["doc_id"] for e in f.get("evidence", [])})),
                        last["decision"] if last else "not reviewed",
                        final[0],
                        final[1] or "",
                        last["reviewer"] if last else "",
                        last["note"] if last else "",
                    )
                ]
            )
        return Response(
            buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="vouchlens-{rid}.csv"'},
        )

    @app.get("/api/engagements/{eid}/documents/{doc_id}/pages/{page}.png")
    def page(eid: str, doc_id: str, page: int):
        lib = Library(folder(engagement(eid)) / "documents")
        if doc_id not in lib or not 1 <= page <= page_count(lib.paths[doc_id]):
            raise HTTPException(404, "No such page")
        return Response(
            page_png(lib.paths[doc_id], page),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/api/metrics")
    def metrics():
        runs = store.all("select status, count(*) as n from runs group by status")
        decided = store.all(
            "select decision, count(*) as n from reviews where id in "
            "(select max(id) from reviews group by run, line_id) group by decision"
        )
        return dict(
            runs={r["status"]: r["n"] for r in runs},
            reviews={r["decision"]: r["n"] for r in decided},
            **call_stats(store.calls()),
        )

    app.state.views = SimpleNamespace(engagements=engagements, run=show, export=export)  # for the static site
    return app


def _cell(v):
    """Stop spreadsheet programs from running text that came out of a third-party document."""
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v
