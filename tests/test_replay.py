import copy
import json

import pytest

from vouchlens.cli import load_demo
from vouchlens.replay import load_recording, recordings
from vouchlens.runner import run
from vouchlens.store import Store


@pytest.fixture(scope="module")
def record(folder):
    findings, _ = run(folder, "rules")
    meta = dict(engine="agent", model="gpt-6.2-sol", set="dev", scale=0.1, at="2026-12-23T16:00:00+00:00")
    return dict(meta=meta, findings=[f.model_dump(mode="json") for f in findings], calls=[])


def test_a_recording_loads_once(folder, tmp_path, record):
    store = Store(tmp_path / "t.db")
    first = load_recording(store, "e", folder, record)
    assert load_recording(store, "e", folder, record) == first
    assert len(store.findings(first)) == len(record["findings"])


def test_a_recording_that_does_not_fit_is_refused(folder, tmp_path, record):
    bad = copy.deepcopy(record)
    next(f for f in bad["findings"] if f["evidence"])["evidence"][0]["quote"] = "never printed anywhere"
    with pytest.raises(ValueError, match="does not fit"):
        load_recording(Store(tmp_path / "t.db"), "e", folder, bad)
    with pytest.raises(ValueError, match="different ledger"):
        load_recording(Store(tmp_path / "u.db"), "e", folder, record | dict(findings=record["findings"][1:]))


def test_the_shipped_recording_still_fits_the_demo(tmp_path):
    """Fails if a change to the generator would leave the published demo showing stale findings."""
    store = Store(tmp_path / "t.db")
    load_demo(store, tmp_path)
    assert recordings()
    assert store.all("select id from runs where status='finished'")


def test_the_static_site_holds_everything_it_shows(tmp_path):
    from vouchlens.site import build

    out = tmp_path / "site"
    build(out, "https://example.com/code")
    saved = json.loads((out / "saved.js").read_text().removeprefix("window.SAVED = ").rstrip(";\n"))
    runs = saved["engagements"][0]["runs"]
    assert [r["engine"] for r in runs] == ["agent", "rules"]
    for r in runs:
        lines = saved["runs"][r["id"]]["lines"]
        assert len(lines) == r["total"] and (out / f"{r['id']}.csv").exists()
        assert all(
            (out / "pages" / f"{e['doc_id']}-{e['page']}.png").exists() for x in lines for e in x["finding"]["evidence"]
        )
    assert 'src="saved.js"' in (out / "index.html").read_text()
