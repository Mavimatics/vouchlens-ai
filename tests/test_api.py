import csv
import io
import time

import httpx2
import pytest
from fastapi.testclient import TestClient

from vouchlens.api import _cell, create_app
from vouchlens.providers import RunAborted, client_for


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


OWNER, VISITOR = "owner-secret-key-000", "visitor-secret-key-111"


@pytest.fixture
def owner_keys(monkeypatch, tmp_path):
    """Everything the server's owner might have set up to pay for their own runs."""
    for name in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.setenv(name, OWNER)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.setenv(name, OWNER)
    for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"):
        monkeypatch.setenv(name, "https://owner-proxy.example")
    saved = tmp_path / "openai_key"
    saved.write_text(OWNER)
    monkeypatch.setattr("vouchlens.providers.KEY_FILE", saved)


@pytest.fixture
def requests_sent(monkeypatch):
    """Every request leaving either SDK, answered as if the key were wrong and echoing it back."""
    sent = []

    def handle(self, request):
        sent.append(request)
        error = dict(type="authentication_error", code="invalid_api_key", message=f"Incorrect key: {VISITOR}")
        return httpx2.Response(401, json=dict(type="error", error=error))

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle)
    return sent


@pytest.mark.parametrize(
    "extra", [{}, dict(api_key=""), dict(api_key="   "), dict(api_key=None), dict(api_key="a\nb" * 9)]
)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_the_agent_never_starts_without_the_visitors_key(site, owner_keys, requests_sent, provider, extra):
    c, eid, *_ = site
    before = c.get("/api/engagements").json()
    r = c.post(f"/api/engagements/{eid}/runs", json=dict(engine="agent", provider=provider, **extra))
    assert r.status_code == 422 and "your own API key" in r.text
    assert c.get("/api/engagements").json() == before and not requests_sent


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_only_the_visitors_key_is_used_and_it_is_not_kept(site, owner_keys, requests_sent, caplog, provider):
    c, eid, *_, data = site
    body = dict(engine="agent", provider=provider, api_key=VISITOR)
    rid = c.post(f"/api/engagements/{eid}/runs", json=body).json()["id"]
    for _ in range(300):
        r = c.get(f"/api/runs/{rid}")
        if r.json()["run"]["status"] == "failed":
            break
        time.sleep(0.1)
    assert "rejected the API key" in r.json()["run"]["error"]
    assert requests_sent
    for q in requests_sent:
        sent = str(q.url) + repr(q.headers.raw)
        assert OWNER not in sent and "owner-proxy" not in sent and VISITOR in sent
    assert VISITOR not in r.text and VISITOR not in caplog.text
    assert not [p for p in data.rglob("*") if p.is_file() and VISITOR.encode() in p.read_bytes()]


def test_a_refused_form_does_not_repeat_the_key(site):
    c, eid, *_ = site
    r = c.post(f"/api/engagements/{eid}/runs", json=dict(provider="openai", api_key=VISITOR, budget_usd=-1))
    assert r.status_code == 422 and VISITOR not in r.text


def test_a_claude_run_stops_if_the_server_adds_its_own_headers(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", f"Authorization: Bearer {OWNER}")
    with pytest.raises(RunAborted):
        client_for("claude-opus-5-6", VISITOR)
