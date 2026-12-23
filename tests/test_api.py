import csv
import io
import time

import pytest
from fastapi.testclient import TestClient

from tickmark.api import _cell, create_app


def upload(folder, **change):
    files = [
        ("ledger", ("ledger.csv", (folder / "ledger.csv").read_bytes())),
        ("fx_rates", ("fx.csv", (folder / "fx_rates.csv").read_bytes())),
    ]
    files += [("documents", (p.name, p.read_bytes())) for p in sorted((folder / "documents").iterdir())]
    data = dict(name="Test", entity="Northgate Instruments Ltd", period_start="2025-01-01", period_end="2025-12-31")
    return dict(data=data | change, files=files)


@pytest.fixture(scope="module")
def site(folder, tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    with TestClient(create_app(data, read_only=False)) as c:
        r = c.post("/api/engagements", **upload(folder))
        assert r.status_code == 201, r.text
        eid = r.json()["id"]
        rid = c.post(f"/api/engagements/{eid}/runs", json=dict(engine="rules")).json()["id"]
        for _ in range(300):
            run = c.get(f"/api/runs/{rid}").json()
            if run["run"]["status"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert run["run"]["status"] == "finished", run["run"]["error"]
        yield c, eid, rid, run, data


def test_run_covers_every_line(site):
    run = site[3]
    assert all(x["finding"] for x in run["lines"]) and len(run["lines"]) == run["run"]["total"]


def test_page_image_and_unknown_documents(site):
    c, eid, _, run, _ = site
    e = next(x["finding"]["evidence"][0] for x in run["lines"] if x["finding"]["evidence"])
    r = c.get(f"/api/engagements/{eid}/documents/{e['doc_id']}/pages/1.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    for bad in ("DOC-999/pages/1", "..%2F..%2Fledger/pages/1", f"{e['doc_id']}/pages/9"):
        assert c.get(f"/api/engagements/{eid}/documents/{bad}.png").status_code == 404


def test_reviews_are_logged_and_exported(site):
    c, _, rid, run, _ = site
    line = run["lines"][0]["line"]["line_id"]
    url = f"/api/runs/{rid}/findings/{line}/reviews"
    assert c.post(url, json=dict(decision="override", reviewer="A", verdict="supported")).status_code == 422
    assert c.post(url, json=dict(decision="agree", reviewer="A")).status_code == 201
    r = c.post(
        url,
        json=dict(decision="override", reviewer="B", verdict="exception", exception_type="wrong_period", note="=cmd"),
    )
    assert [x["reviewer"] for x in r.json()] == ["A", "B"]
    rows = {x["line_id"]: x for x in csv.DictReader(io.StringIO(c.get(f"/api/runs/{rid}/export.csv").text))}
    assert rows[line]["final_exception_type"] == "wrong_period" and rows[line]["note"] == "'=cmd"
    other = run["lines"][1]["line"]["line_id"]
    assert rows[other]["review"] == "not reviewed" and rows[other]["final"] == ""


def test_other_websites_cannot_start_runs(site):
    c, eid, *_ = site
    r = c.post(f"/api/engagements/{eid}/runs", json=dict(engine="rules"), headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_bad_uploads_are_refused_and_leave_nothing_behind(site, folder):
    c, *_, data = site
    before = set((data / "engagements").iterdir())
    broken = upload(folder)
    broken["files"].append(("documents", ("notes.pdf", b"not a pdf")))
    assert c.post("/api/engagements", **broken).status_code == 422
    assert c.post("/api/engagements", **upload(folder, period_end="2024-01-01")).status_code == 422
    assert set((data / "engagements").iterdir()) == before


def test_read_only_demo(site):
    *_, data = site
    with TestClient(create_app(data, read_only=True)) as c:
        assert c.get("/api/engagements").json()
        assert c.post("/api/engagements/x/runs", json=dict(engine="agent")).status_code == 403


def test_spreadsheet_formulas_are_defused():
    assert _cell("=1+1") == "'=1+1" and _cell("plain") == "plain" and _cell(-5.0) == -5.0
