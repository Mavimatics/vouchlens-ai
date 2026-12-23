"""The rules-only engine: label parsing, reference matching and arithmetic. No model calls.

It is meant to be a fair opponent, not a strawman. It reads scans with OCR, copes with every
invoice layout in the development set, sums part-postings, spots duplicates, and tries VAT
and currency explanations before calling a difference a mismatch.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from rapidfuzz import fuzz
from rapidfuzz.distance import OSA

from .documents import Document, Library, Page, Word, norm
from .models import Evidence, Finding, LedgerLine, Policy, RateTable

LABELS = {
    "number": ["credit note no", "invoice no", "invoice number", "rechnung nr", "reference", "txn"],
    "issued": ["rechnungsdatum", "invoice date", "issued", "date"],
    "delivered": ["lieferdatum", "delivered", "delivery date", "service period", "service date"],
    "net": ["net total", "nettobetrag", "subtotal", "net amount"],
    "credits": ["against invoice", "credits"],
    "vat": ["includes vat at 20%", "vat @ 20%", "vat 20%", "mwst"],
    "gross": ["total due", "amount payable", "gesamtbetrag", "credit total", "total gbp", "grand total"],
}
DATE = re.compile(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{1,2} [A-Z][a-z]{2} \d{4}")
MONEY = re.compile(r"\d[\d.,]*[.,]\d{2}(?!\d)")


@dataclass
class Facts:
    doc_id: str
    text: str
    number: str = ""
    credits: str = ""
    issued: date | None = None
    delivered: tuple[date, date] | None = None
    net: float | None = None
    vat: float | None = None
    gross: float | None = None
    currency: str = "GBP"
    quotes: dict[str, str] | None = None


def parse_money(s: str) -> float | None:
    m = MONEY.search(s.replace(" ", ""))
    if not m:
        return None
    t = m.group()
    return float(re.sub(r"[.,]", "", t[:-3]) + "." + t[-2:])


def parse_dates(s: str) -> list[date]:
    out = []
    for t in DATE.findall(s):
        for fmt in ("%d/%m/%Y", "%d.%m.%Y", "%d/%m/%y", "%d %b %Y"):
            try:
                out.append(datetime.strptime(t, fmt).date())
                break
            except ValueError:
                continue
    return out


def _find_label(line: list[Word], label: str) -> tuple[int, int] | None:
    want = norm(label)
    for i in range(len(line)):
        got = ""
        for j in range(i, min(i + 5, len(line))):
            got += norm(line[j].text)
            if got == want:
                return i, j + 1
    return None


def _value(page: Page, li: int, start: int, end: int) -> str:
    """Text to the right of a label, or failing that directly beneath it."""
    lines = page.lines
    line = lines[li]
    right = " ".join(w.text for w in line[end:]).lstrip(":. ")
    if re.search(r"\d", right):
        return right
    if li + 1 >= len(lines):
        return ""
    x0 = line[start].box[0] - 0.01
    later = [w.box[0] for w in line[end:]]
    x1 = min(later) - 0.01 if later else 1.0
    return " ".join(w.text for w in lines[li + 1] if x0 <= w.box[0] < x1)


def parse(doc: Document) -> Facts:
    f = Facts(doc.doc_id, doc.text, quotes={})
    for page in doc.pages:
        for key, labels in LABELS.items():
            for label in labels:
                if key in f.quotes:
                    break
                for li, line in enumerate(page.lines):
                    hit = _find_label(line, label)
                    if not hit:
                        continue
                    raw = _value(page, li, *hit)
                    value = _convert(key, raw)
                    if value is not None:
                        setattr(f, key, value)
                        f.quotes[key] = raw.strip()
                        break
    if "€" in f.text or "EUR" in f.text:
        f.currency = "EUR"
    elif "$" in f.text or "USD" in f.text:
        f.currency = "USD"
    if f.issued is None and (found := DATE.search(f.text)) and (dates := parse_dates(found.group())):
        f.issued, f.quotes["issued"] = dates[0], found.group()
    if f.net is None and f.gross is not None:
        f.net = round(f.gross - (f.vat or 0), 2)
        f.quotes["net"] = f.quotes["gross"]
    return f


def _convert(key, raw):
    if key in ("number", "credits"):
        m = re.search(r"\S*\d\S*", raw)
        return m.group() if m else None
    dates = parse_dates(raw)
    if key == "issued":
        return dates[0] if dates else None
    if key == "delivered":
        return (dates[0], dates[-1]) if dates else None
    return parse_money(raw)


class RulesEngine:
    name = "rules"

    def __init__(self, ledger: list[LedgerLine], library: Library, rates: RateTable, policy: Policy):
        self.ledger, self.library, self.rates, self.policy = ledger, library, rates, policy
        library.preload()
        self.facts = {d: parse(library.get(d)) for d in library}
        self.matches = {line.line_id: self._match(line) for line in ledger}
        self.by_doc = defaultdict(list)
        for line in ledger:
            if m := self.matches[line.line_id]:
                self.by_doc[m.doc_id].append(line)

    def _match(self, line: LedgerLine) -> Facts | None:
        ref = norm(line.reference)
        best, score = None, 0.0
        for f in self.facts.values():
            supplier = self._supplier_ok(line, f)
            number = norm(f.number)
            s = 0.0
            if ref and number:
                if ref == number:
                    s = 3.0
                elif supplier and OSA.distance(ref, number) <= 1:  # one slip, including swapped digits
                    s = 1.8
            gbp = self._gbp(f)
            if supplier and f.issued and gbp is not None and abs(line.posting_date - f.issued) <= timedelta(45):
                close = min(abs(line.amount_gbp - x) for x in (gbp, f.gross or gbp))
                if close <= self.policy.tolerance_gbp:
                    s += 1.5
                elif not ref:
                    s += 0.2
            if s > score:
                best, score = f, s
        return best if score >= 1.5 else None

    def _combined(self, line: LedgerLine) -> list[Facts]:
        """Several references on one line, the later ones possibly shortened to their last digits."""
        refs = [norm(x) for x in re.split(r"[+&,;]", line.reference) if norm(x)]
        if len(refs) < 2:
            return []
        out = []
        for ref in refs:
            hits = [f for f in self.facts.values() if norm(f.number).endswith(ref) and self._supplier_ok(line, f)]
            if len(hits) != 1 or self._gbp(hits[0]) is None:
                return []
            out.append(hits[0])
        return out

    def _supplier_ok(self, line: LedgerLine, f: Facts) -> bool:
        return fuzz.partial_ratio(norm(line.supplier), norm(f.text)) >= 88

    def _gbp(self, f: Facts, amount: float | None = None) -> float | None:
        amount = f.net if amount is None else amount
        if amount is None or f.issued is None:
            return None
        try:
            return self.rates.to_gbp(amount, f.currency, f.issued)
        except KeyError:
            return None

    def vouch(self, line: LedgerLine) -> Finding:
        t = time.perf_counter()
        out = self._vouch(line)
        out.seconds = round(time.perf_counter() - t, 4)
        return out

    def _vouch(self, line: LedgerLine) -> Finding:
        f, p = self.matches[line.line_id], self.policy

        def finding(verdict, exc, why, *fields, **kw):
            ev = [Evidence(doc_id=f.doc_id, field=k, quote=f.quotes[k]) for k in fields if f and k in f.quotes]
            return Finding(line_id=line.line_id, verdict=verdict, exception_type=exc, rationale=why, evidence=ev, **kw)

        if f is None and (parts := self._combined(line)):
            total = round(sum(self._gbp(x) for x in parts), 2)
            ev = [Evidence(doc_id=x.doc_id, field="net", quote=x.quotes["net"]) for x in parts]
            ok = abs(total - line.amount_gbp) <= p.tolerance_gbp
            return Finding(
                line_id=line.line_id,
                verdict="supported" if ok else "exception",
                exception_type=None if ok else "amount_mismatch",
                evidence=ev,
                expected_gbp=total,
                rationale=f"The {len(parts)} invoices named total {total:.2f}.",
            )
        if f is None:
            return finding("exception", "missing_evidence", "No document matches this reference, supplier and amount.")
        gbp = self._gbp(f)
        if gbp is None:
            return finding("needs_review", None, "The document was matched but its amount or date could not be read.")
        if fuzz.partial_ratio(norm(p.entity), norm(f.text)) < 88 and "txn" not in f.text.lower():
            return finding("exception", "wrong_entity", f"The document does not name {p.entity}.", "number", "net")
        if not self._supplier_ok(line, f):
            return finding(
                "exception", "wrong_supplier", f"The document does not name {line.supplier}.", "number", "net"
            )
        start, end = f.delivered or (f.issued, f.issued)
        if start > p.period_end or end < p.period_start:
            return finding(
                "exception", "wrong_period", f"Delivered {start} to {end}, outside the financial year.", "delivered"
            )
        tol = p.tolerance_gbp
        same = sorted(self.by_doc[f.doc_id], key=lambda x: (x.posting_date, x.line_id))
        others = [x.line_id for x in same if x is not line]
        full = [x for x in same if abs(x.amount_gbp - gbp) <= tol]
        if line in full:
            if line is not full[0]:
                return finding(
                    "exception",
                    "duplicate",
                    f"{full[0].line_id} already records this invoice in full.",
                    "number",
                    "net",
                    related_lines=[full[0].line_id],
                    expected_gbp=0.0,
                )
            return finding(
                "supported",
                None,
                "Supplier, amount, period and customer agree.",
                "number",
                "net",
                "delivered",
                expected_gbp=gbp,
            )
        if len(same) > 1 and abs(sum(x.amount_gbp for x in same) - gbp) <= tol:
            return finding(
                "supported",
                None,
                "Part-postings add up to the invoice.",
                "number",
                "net",
                related_lines=others,
                expected_gbp=gbp,
            )
        for cn in self.facts.values():
            if cn.credits and norm(cn.credits) == norm(f.number) and (less := self._gbp(cn)) is not None:
                if abs(line.amount_gbp - (gbp - less)) <= tol:
                    out = finding(
                        "supported",
                        None,
                        f"Invoice less credit note {cn.number}.",
                        "number",
                        "net",
                        expected_gbp=round(gbp - less, 2),
                    )
                    out.evidence.append(Evidence(doc_id=cn.doc_id, field="net", quote=cn.quotes["net"]))
                    return out
        gross = self._gbp(f, f.gross) if f.gross else None
        if gross and f.vat and abs(line.amount_gbp - gross) <= tol:
            return finding(
                "exception", "vat_error", "Posted at the VAT-inclusive total.", "net", "gross", expected_gbp=gbp
            )
        if f.currency != "GBP":
            rate = self.rates.rate(f.currency, f.issued)
            if min(abs(line.amount_gbp - f.net), abs(line.amount_gbp - f.net / rate)) <= tol:
                return finding(
                    "exception",
                    "fx_error",
                    f"{f.currency} amount was not converted at {rate}.",
                    "net",
                    "issued",
                    expected_gbp=gbp,
                )
        return finding(
            "exception",
            "amount_mismatch",
            f"Ledger has {line.amount_gbp:.2f}, document {gbp:.2f}.",
            "number",
            "net",
            expected_gbp=gbp,
        )
