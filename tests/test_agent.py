"""Drives the real SDK and agent loop against a scripted HTTP server.

These tests check plumbing and guardrails. They say nothing about how well a model vouches;
only `tickmark evaluate --engine agent` measures that.
"""

import json
import shutil

import anthropic
import httpx2
import pytest

from tickmark.agent import Card, RunAborted
from tickmark.evaluate import read_truth
from tickmark.models import read_ledger
from tickmark.runner import run

CARD = Card(
    kind="invoice",
    issuer="X Ltd",
    other_names=[],
    number="1",
    refers_to="",
    billed_to="",
    issued=None,
    delivered_from=None,
    delivered_to=None,
    currency="GBP",
    net=1,
    vat=0,
    gross=1,
    summary="x",
)


def use(name, args, i=0):
    return dict(type="tool_use", id=f"toolu_{name}_{i}", name=name, input=args)


def reply(blocks, stop="tool_use", tokens=1000):
    return httpx2.Response(
        200,
        json=dict(
            id="msg_1",
            type="message",
            role="assistant",
            model="claude-opus-5-6",
            content=blocks,
            stop_reason=stop,
            stop_sequence=None,
            usage=dict(
                input_tokens=tokens, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0
            ),
        ),
    )


class Script:
    """Answers index requests with a fixed card and vouching requests with `policy(line, turn, body)`."""

    def __init__(self, policy):
        self.policy, self.bodies = policy, []

    def __call__(self, request):
        body = json.loads(request.content)
        self.bodies.append(body)
        if "tools" not in body:
            return reply([dict(type="text", text=CARD.model_dump_json())], "end_turn")
        line = json.loads(body["messages"][0]["content"].split("\n")[1])
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        return self.policy(line, turn, body)

    @property
    def client(self):
        http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self))
        return anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)


@pytest.fixture
def one(folder, tmp_path):
    """The small engagement cut down to a single clean line, and the document behind it."""
    out = tmp_path / "one"
    shutil.copytree(folder, out)
    t = next(t for t in read_truth(folder / "truth.json").values() if t.scenario == "clean")
    rows = (folder / "ledger.csv").read_text().splitlines()
    (out / "ledger.csv").write_text("\n".join([rows[0], *(r for r in rows if r.startswith(t.line_id))]) + "\n")
    for p in (out / "documents").iterdir():
        if p.stem != t.doc_ids[0]:
            p.unlink()
    return out, read_ledger(out / "ledger.csv")[0], t.doc_ids[0]


def finding(line, doc, **kw):
    return (
        dict(
            verdict="supported",
            exception_type=None,
            rationale="Agrees.",
            related_lines=[],
            expected_gbp=line.amount_gbp,
            evidence=[dict(doc_id=doc, page=1, field="number", quote=line.reference)],
        )
        | kw
    )


def test_happy_path(one):
    folder, line, doc = one
    script = Script(
        lambda ln, turn, body: reply(
            [use("open_document", dict(doc_id=doc))] if turn == 0 else [use("submit_finding", finding(line, doc))]
        )
    )
    (f,), meter = run(folder, "agent", client=script.client)
    assert f.verdict == "supported" and f.evidence[0].boxes
    assert len(meter.calls) == 3 and meter.spent == pytest.approx(3 * (1000 * 4 + 100 * 20) / 1e6)
    opened = script.bodies[-1]["messages"][2]["content"][0]["content"]
    assert opened[0]["type"] == "image"
    # Every request is an extension of the last, which caching and replayed thinking both need.
    assert script.bodies[-1]["messages"][:1] == script.bodies[-2]["messages"]
    # A second run reuses the index cards.
    _, again = run(folder, "agent", client=script.client)
    assert len(again.calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        dict(evidence=[dict(doc_id="DOC-404", page=1, field="net", quote="1")]),
        dict(expected_gbp=0.5),
        dict(verdict="approved"),
    ],
)
def test_unsound_findings_are_never_accepted(one, bad):
    folder, line, doc = one
    script = Script(
        lambda ln, turn, body: reply(
            [use("open_document", dict(doc_id=doc))] if turn == 0 else [use("submit_finding", finding(line, doc) | bad)]
        )
    )
    (f,), _ = run(folder, "agent", client=script.client)
    assert f.verdict == "needs_review"


def test_citing_an_unopened_document_is_sent_back(one):
    folder, line, doc = one

    def policy(ln, turn, body):
        return reply(
            [use("open_document", dict(doc_id=doc))] if turn == 1 else [use("submit_finding", finding(line, doc))]
        )

    script = Script(policy)
    (f,), _ = run(folder, "agent", client=script.client)
    sent_back = script.bodies[2]["messages"][2]["content"][0]
    assert sent_back["is_error"] and "without opening" in sent_back["content"]
    assert f.verdict == "supported"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "end_turn", "schema_enforcement_failed"])
def test_a_model_that_never_answers_goes_to_a_person(one, stop):
    folder, line, _ = one
    script = Script(lambda *a: reply([dict(type="text", text="Looks fine to me.")], stop))
    (f,), _ = run(folder, "agent", client=script.client)
    assert f.verdict == "needs_review"


def test_budget_stops_new_calls_and_clears_nothing(folder, tmp_path):
    out = tmp_path / "all"
    shutil.copytree(folder, out)
    script = Script(lambda *a: pytest.fail("no vouching call should be made"))
    findings, meter = run(out, "agent", client=script.client, budget_usd=0.02, workers=1)
    assert meter.spent < 0.02 + 0.007
    assert {f.verdict for f in findings} == {"needs_review"}


def test_service_errors_reach_a_person_but_a_bad_key_stops_the_run(one):
    folder, _, _ = one
    down = Script(lambda *a: httpx2.Response(500, json=dict(type="error", error=dict(type="api_error", message="x"))))
    (f,), meter = run(folder, "agent", client=down.client)
    assert f.verdict == "needs_review" and meter.calls[-1].error == "InternalServerError"
    denied = Script(
        lambda *a: httpx2.Response(
            401, json=dict(type="error", error=dict(type="authentication_error", message="invalid key"))
        )
    )
    with pytest.raises(RunAborted, match="invalid key"):
        run(folder, "agent", client=denied.client)
