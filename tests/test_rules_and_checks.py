import shutil
from datetime import date

import pytest

from vouchlens.documents import Library, Page, Word, locate
from vouchlens.evaluate import read_truth, score, wilson
from vouchlens.models import Evidence, Finding, Policy, RateTable, read_ledger
from vouchlens.rules import parse_money
from vouchlens.runner import run
from vouchlens.verify import verify


def words(*texts):
    return [Word(t, (0.1 * i, 0.1, 0.1 * i + 0.08, 0.12)) for i, t in enumerate(texts)]


def test_quote_must_sit_on_word_boundaries():
    page = Page(1, words("Net", "total", "£1,246.69"), "text")
    assert locate(page, "Net total £1,246.69")[0] == "exact"
    assert locate(page, "£1,246.69")[0] == "exact"
    assert locate(page, "246.69")[0] == "not_found"


def test_near_miss_quotes_pass_only_on_scans():
    texts = words("Invoice", "no:", "PF-5I34")
    assert locate(Page(1, texts, "ocr"), "Invoice no: PF-5134")[0] == "approximate"
    assert locate(Page(1, texts, "text"), "Invoice no: PF-5134")[0] == "not_found"


@pytest.mark.parametrize(
    "raw,value", [("£1,246.69", 1246.69), ("1.234,56 €", 1234.56), ("12.00", 12.0), ("none", None)]
)
def test_parse_money(raw, value):
    assert parse_money(raw) == value


def test_rates_convert_by_invoice_month():
    rates = RateTable({("2025-03", "EUR"): 0.85})
    assert rates.to_gbp(100, "eur", date(2025, 3, 31)) == 85.0
    with pytest.raises(KeyError):
        rates.rate("EUR", date(2025, 4, 1))


def test_engines_work_without_the_answer_key(folder, tmp_path):
    """The key must never be an input, or every score would be worthless."""
    blind = tmp_path / "blind"
    shutil.copytree(folder, blind, ignore=shutil.ignore_patterns("truth.json"))
    findings, _ = run(blind, "rules")
    with_key, _ = run(folder, "rules")
    assert [f.model_dump(exclude={"seconds"}) for f in findings] == [
        f.model_dump(exclude={"seconds"}) for f in with_key
    ]


def test_rules_clear_no_planted_error(folder):
    findings, meter = run(folder, "rules")
    s = score(findings, read_truth(folder / "truth.json"))
    assert s["errors_caught"]["value"] == 1.0
    assert meter.spent == 0


@pytest.fixture
def ctx(folder):
    ledger = {x.line_id: x for x in read_ledger(folder / "ledger.csv")}
    truth = read_truth(folder / "truth.json")
    t = next(t for t in truth.values() if t.scenario == "clean")
    line = ledger[t.line_id]
    policy = Policy.model_validate_json((folder / "policy.json").read_text())
    return line, ledger, Library(folder / "documents"), policy, t.doc_ids[0]


def supported(line, doc, **kw):
    kw = dict(expected_gbp=line.amount_gbp, evidence=[Evidence(doc_id=doc, quote=line.reference)]) | kw
    return Finding(line_id=line.line_id, verdict="supported", rationale="", **kw)


def test_verify_accepts_a_sound_finding(ctx):
    line, ledger, lib, policy, doc = ctx
    f = supported(line, doc)
    assert verify(f, line, ledger, lib, policy) == []
    assert f.evidence[0].located == "exact" and f.evidence[0].boxes


@pytest.mark.parametrize(
    "change,problem",
    [
        (dict(evidence=[]), "needs evidence"),
        (dict(evidence=[Evidence(doc_id="DOC-999", quote="x")]), "does not exist"),
        (dict(expected_gbp=1.0), "do not agree"),
        (dict(expected_gbp=None), "needs expected_gbp"),
        (dict(related_lines=["L999"]), "invalid entries"),
    ],
)
def test_verify_rejects(ctx, change, problem):
    line, ledger, lib, policy, doc = ctx
    assert any(problem in p for p in verify(supported(line, doc, **change), line, ledger, lib, policy))


def test_verify_rejects_an_invented_quote(ctx):
    line, ledger, lib, policy, doc = ctx
    f = supported(line, doc, evidence=[Evidence(doc_id=doc, quote="Approved by the audit partner")])
    assert any("is not on page" in p for p in verify(f, line, ledger, lib, policy))


def test_abstaining_on_everything_scores_badly(folder):
    truth = read_truth(folder / "truth.json")
    s = score([Finding(line_id=k, verdict="needs_review", rationale="") for k in truth], truth)
    assert s["errors_caught"]["value"] == 1.0 and s["false_alarms"]["value"] == 1.0
    assert s["errors_named_correctly"]["value"] == 0.0


def test_wilson_interval_is_not_degenerate_at_the_ends():
    lo, hi = wilson(36, 36)
    assert 0.9 < lo < 0.91 and hi == 1.0
    assert wilson(0, 0) is None
