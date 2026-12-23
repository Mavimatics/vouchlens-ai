"""Machine checks applied to every finding, whichever engine produced it.

A model can misquote. These checks do not trust it: each cited document must exist, each
quote must be on the page, and a "supported" verdict must add up from the ledger itself.
"""

from __future__ import annotations

from .documents import Library, locate
from .models import Finding, LedgerLine, Policy


def verify(f: Finding, line: LedgerLine, ledger: dict[str, LedgerLine], lib: Library, policy: Policy) -> list[str]:
    """Fill in evidence locations and return a list of problems (empty means it holds up)."""
    problems = []
    for e in f.evidence:
        e.located, e.boxes = None, []
        if e.doc_id not in lib:
            problems.append(f"cited document {e.doc_id} does not exist")
            e.located = "not_found"
            continue
        doc = lib.get(e.doc_id)
        if not 1 <= e.page <= len(doc.pages):
            problems.append(f"{e.doc_id} has no page {e.page}")
            e.located = "not_found"
            continue
        page = doc.pages[e.page - 1]
        e.located, e.boxes = locate(page, e.quote)
        # A scan may defeat OCR but not the reader, so an unlocated scan quote is shown to the
        # reviewer as unconfirmed and is not treated as an error.
        if e.located == "not_found" and page.source == "text":
            problems.append(f'quote "{e.quote}" is not on page {e.page} of {e.doc_id}')

    unknown = [x for x in f.related_lines if x not in ledger or x == line.line_id]
    if unknown:
        problems.append(f"related_lines has invalid entries: {', '.join(unknown)}")

    if f.verdict == "exception" and f.exception_type is None:
        problems.append("an exception needs an exception_type")
    if f.verdict != "exception" and f.exception_type is not None:
        problems.append("only an exception may have an exception_type")
    if f.verdict == "exception" and f.exception_type != "missing_evidence" and not f.evidence:
        problems.append("an exception about a document must quote that document")

    if f.verdict == "supported":
        if not f.evidence:
            problems.append("a supported verdict needs evidence")
        if f.expected_gbp is None:
            problems.append("a supported verdict needs expected_gbp")
        elif not unknown:
            posted = line.amount_gbp + sum(ledger[x].amount_gbp for x in f.related_lines)
            if abs(posted - f.expected_gbp) > policy.tolerance_gbp + 1e-9:
                problems.append(
                    f"amounts do not agree: ledger lines total {posted:.2f}, documents support {f.expected_gbp:.2f}"
                )
    return problems


def describe(f: Finding) -> list[str]:
    """Plain-language check results for the review screen."""
    n = len(f.evidence)
    out = []
    if n:
        exact = sum(e.located == "exact" for e in f.evidence)
        near = sum(e.located == "approximate" for e in f.evidence)
        out.append(f"{exact} of {n} quotes found word for word" + (f", {near} close match on a scan" if near else ""))
        if lost := n - exact - near:
            out.append(f"{lost} quote{'s' if lost > 1 else ''} could not be confirmed by machine; check by eye")
    if f.verdict == "supported":
        out.append("Ledger and document amounts agree")
    return out
