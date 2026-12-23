"""Drives the real SDK and agent loop against a scripted HTTP server.

These tests check plumbing and guardrails. They say nothing about how well a model vouches;
only `vouchlens evaluate --engine agent` measures that.
"""

import json
import shutil

import anthropic
import httpx2
import openai
import pytest

from vouchlens.agent import Card
from vouchlens.evaluate import read_truth
from vouchlens.meter import PRICES
from vouchlens.models import read_ledger
from vouchlens.providers import RunAborted, openai_key
from vouchlens.runner import run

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
    return dict(id=f"call_{name}_{i}", name=name, args=args)


class Script:
    """Answers index requests with a fixed card and vouching requests with `policy(line, turn, conversation)`.

    `policy` returns a list of tool calls, a stop reason with no tool calls, or an HTTP status to fail with.
    """

    def __init__(self, provider, policy):
        self.provider, self.policy, self.bodies = provider, policy, []

    def __call__(self, request):
        body = json.loads(request.content)
        self.bodies.append(body)
        if "tools" not in body:
            return self.wrap([], "done", CARD.model_dump_json())
        talk = body["input" if self.provider == "openai" else "messages"]
        first = next(m for m in talk if m["role"] == "user")["content"][0]["text"]
        turn = sum(m.get("role") == "assistant" or m.get("type") == "reasoning" for m in talk)
        out = self.policy(json.loads(first.split("\n")[1]), turn, body)
        if isinstance(out, int):
            return httpx2.Response(out, json=dict(type="error", error=dict(type="x", code=None, message="invalid key")))
        return self.wrap(out, "tools") if isinstance(out, list) else self.wrap([], out, "Looks fine to me.")

    def wrap(self, calls, stop, text=""):
        if self.provider == "openai":
            out = [dict(type="reasoning", id="rs_1", summary=[], encrypted_content="opaque")]
            for c in calls:
                out.append(
                    dict(
                        type="function_call",
                        id="fc_" + c["id"],
                        call_id=c["id"],
                        name=c["name"],
                        arguments=json.dumps(c["args"]),
                        status="completed",
                    )
                )
            if text:
                part = (
                    dict(type="refusal", refusal=text)
                    if stop == "refusal"
                    else dict(type="output_text", text=text, annotations=[])
                )
                out.append(dict(type="message", id="msg_1", role="assistant", status="completed", content=[part]))
            cut = stop == "max_output_tokens"
            return httpx2.Response(
                200,
                json=dict(
                    id="resp_1",
                    object="response",
                    created_at=0,
                    model="gpt-6.2-sol",
                    output=out,
                    status="incomplete" if cut else "completed",
                    incomplete_details=dict(reason=stop) if cut else None,
                    parallel_tool_calls=True,
                    tool_choice="auto",
                    tools=[],
                    usage=dict(
                        input_tokens=1000,
                        output_tokens=100,
                        total_tokens=1100,
                        input_tokens_details=dict(cached_tokens=400, cache_write_tokens=100),
                        output_tokens_details=dict(reasoning_tokens=50),
                    ),
                ),
            )
        blocks = [dict(type="text", text=text)] if text else []
        blocks += [dict(type="tool_use", id=c["id"], name=c["name"], input=c["args"]) for c in calls]
        return httpx2.Response(
            200,
            json=dict(
                id="msg_1",
                type="message",
                role="assistant",
                model="claude-opus-5-6",
                content=blocks,
                stop_reason={"tools": "tool_use", "done": "end_turn"}.get(stop, stop),
                stop_sequence=None,
                usage=dict(
                    input_tokens=500, output_tokens=100, cache_read_input_tokens=400, cache_creation_input_tokens=100
                ),
            ),
        )

    def run(self, folder, **kw):
        sdk, model = (openai, "gpt-6.2-sol") if self.provider == "openai" else (anthropic, "claude-opus-5-6")
        http = sdk.DefaultHttpxClient(transport=httpx2.MockTransport(self))
        make = openai.OpenAI if self.provider == "openai" else anthropic.Anthropic
        return run(folder, "agent", client=make(api_key="test", http_client=http, max_retries=0), model=model, **kw)


@pytest.fixture(params=["anthropic", "openai"])
def scripted(request):
    return lambda policy: Script(request.param, policy)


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


def test_happy_path(one, scripted):
    folder, line, doc = one
    script = scripted(
        lambda ln, turn, body: (
            [use("open_document", dict(doc_id=doc))] if turn == 0 else [use("submit_finding", finding(line, doc))]
        )
    )
    (f,), meter = script.run(folder)
    assert f.verdict == "supported" and f.evidence[0].boxes
    a, b, read, write = PRICES[meter.calls[0].model]
    assert len(meter.calls) == 3
    assert meter.spent == pytest.approx(3 * (500 * a + 100 * b + 400 * read + 100 * write) / 1e6)
    before, after = (b.get("input") or b["messages"] for b in script.bodies[-2:])
    # Every request extends the last, which caching and replayed reasoning both need.
    assert after[: len(before)] == before
    assert "image/png" in json.dumps(after[len(before) :])
    if script.provider == "openai":
        assert script.bodies[-1]["store"] is False
        assert [x["type"] for x in after[len(before) :]] == ["reasoning", "function_call", "function_call_output"]
    # A second run reuses the index cards.
    _, again = script.run(folder)
    assert len(again.calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        dict(evidence=[dict(doc_id="DOC-404", page=1, field="net", quote="1")]),
        dict(expected_gbp=0.5),
        dict(verdict="approved"),
    ],
)
def test_unsound_findings_are_never_accepted(one, scripted, bad):
    folder, line, doc = one
    script = scripted(
        lambda ln, turn, body: (
            [use("open_document", dict(doc_id=doc))] if turn == 0 else [use("submit_finding", finding(line, doc) | bad)]
        )
    )
    (f,), _ = script.run(folder)
    assert f.verdict == "needs_review"


def test_citing_an_unopened_document_is_sent_back(one, scripted):
    folder, line, doc = one
    script = scripted(
        lambda ln, turn, body: (
            [use("open_document", dict(doc_id=doc))] if turn == 1 else [use("submit_finding", finding(line, doc))]
        )
    )
    (f,), _ = script.run(folder)
    assert "without opening" in json.dumps(script.bodies[2])
    assert f.verdict == "supported"


@pytest.mark.parametrize("stop", ["refusal", "max_output_tokens", "done"])
def test_a_model_that_never_answers_goes_to_a_person(one, scripted, stop):
    (f,), _ = scripted(lambda *a: stop).run(one[0])
    assert f.verdict == "needs_review"


def test_budget_stops_new_calls_and_clears_nothing(folder, tmp_path, scripted):
    out = tmp_path / "all"
    shutil.copytree(folder, out, ignore=shutil.ignore_patterns(".cards"))
    script = scripted(lambda *a: pytest.fail("no vouching call should be made"))
    findings, meter = script.run(out, budget_usd=0.005, workers=1)
    assert meter.spent < 0.005 + 0.006
    assert {f.verdict for f in findings} == {"needs_review"}


def test_service_errors_reach_a_person_but_a_bad_key_stops_the_run(one, scripted):
    (f,), meter = scripted(lambda *a: 500).run(one[0])
    assert f.verdict == "needs_review" and meter.calls[-1].error == "ServiceError"
    with pytest.raises(RunAborted, match="rejected the API key"):
        scripted(lambda *a: 401).run(one[0])


def test_running_out_of_openai_credit_stops_the_run(one):
    def broke(request):
        return httpx2.Response(429, json=dict(error=dict(code="insufficient_quota", message="quota", type="x")))

    http = openai.DefaultHttpxClient(transport=httpx2.MockTransport(broke))
    client = openai.OpenAI(api_key="test", http_client=http, max_retries=0)
    with pytest.raises(RunAborted, match="no credit"):
        run(one[0], "agent", client=client, model="gpt-6.2-sol")


def test_openai_key_comes_from_the_environment_or_a_private_file(tmp_path, monkeypatch):
    monkeypatch.setattr("vouchlens.providers.KEY_FILE", tmp_path / "key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RunAborted, match="no OpenAI key"):
        openai_key()
    (tmp_path / "key").write_text("from-file\n")
    assert openai_key() == "from-file"
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert openai_key() == "from-env"
