"""Shared data types and the vouching policy both engines are held to."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["supported", "exception", "needs_review"]

ExceptionType = Literal[
    "amount_mismatch",
    "wrong_supplier",
    "wrong_period",
    "duplicate",
    "missing_evidence",
    "fx_error",
    "vat_error",
    "wrong_entity",
]
EXCEPTION_TYPES: tuple[str, ...] = ExceptionType.__args__


class Policy(BaseModel):
    entity: str
    period_start: date
    period_end: date
    tolerance_gbp: float = 1.00

    def as_text(self) -> str:
        return f"""\
1. Entity. Expenses must be invoiced to {self.entity}. An invoice addressed to anyone else is `wrong_entity`. \
Till receipts often name no customer; that alone is not an exception.
2. Period. The financial year runs {self.period_start} to {self.period_end}. An expense belongs to the year in \
which the goods or services were delivered, whatever the invoice date. Outside the year is `wrong_period`.
3. Amount. The ledger holds the net cost in GBP. Recoverable VAT is posted elsewhere, so a line posted at the \
VAT-inclusive total is `vat_error`. Differences up to GBP {self.tolerance_gbp:.2f} are accepted as rounding. \
Any other unexplained difference is `amount_mismatch`.
4. Currency. Foreign invoices are converted at the average rate for the month of the invoice date, from the \
engagement's rate table. A line posted without conversion, or converted the wrong way, is `fx_error`.
5. Supplier. The ledger supplier must be the business that issued the document. A trading name is fine when the \
document itself links the two names. Otherwise it is `wrong_supplier`.
6. Duplicates. When one invoice is posted in full more than once, the later posting is `duplicate` and the first \
stands. Part-postings that add up to the invoice are not duplicates, nor are separate invoices for a recurring charge.
7. Several documents. One line may cover several invoices, or an invoice less its credit note, if they add up.
8. References. A mistyped reference is not an exception when supplier, amount and date all agree.
9. Missing evidence. If no document in the file supports the line, it is `missing_evidence`."""


class LedgerLine(BaseModel):
    line_id: str
    posting_date: date
    supplier: str
    reference: str = ""
    description: str = ""
    account: str = ""
    amount_gbp: float


class Evidence(BaseModel):
    """A quote from a source document, plus what a machine check made of it."""

    doc_id: str
    page: int = 1
    field: str = ""
    quote: str
    # Set by verify.py, never by the engine that produced the finding.
    located: Literal["exact", "approximate", "not_found"] | None = None
    boxes: list[tuple[float, float, float, float]] = Field(default_factory=list)


class Finding(BaseModel):
    line_id: str
    verdict: Verdict
    exception_type: ExceptionType | None = None
    rationale: str
    evidence: list[Evidence] = Field(default_factory=list)
    related_lines: list[str] = Field(default_factory=list)
    expected_gbp: float | None = None
    checks: list[str] = Field(default_factory=list)
    seconds: float = 0.0
    cost_usd: float = 0.0


class Truth(BaseModel):
    line_id: str
    scenario: str
    verdict: Literal["supported", "exception"]
    exception_type: ExceptionType | None = None
    doc_ids: list[str] = Field(default_factory=list)
    note: str = ""


LEDGER_COLUMNS = list(LedgerLine.model_fields)


def read_ledger(path: Path) -> list[LedgerLine]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"line_id", "posting_date", "supplier", "amount_gbp"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"ledger is missing columns: {', '.join(sorted(missing))}")
        lines = [LedgerLine(**{k: v for k, v in row.items() if k in LEDGER_COLUMNS}) for row in reader]
    ids = [line.line_id for line in lines]
    if len(ids) != len(set(ids)):
        raise ValueError("ledger has repeated line_id values")
    return lines


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class RateTable:
    """Monthly average rates: how many GBP one unit of a currency buys."""

    def __init__(self, rates: dict[tuple[str, str], float]):
        self.rates = rates

    @classmethod
    def read(cls, path: Path) -> RateTable:
        with path.open(newline="", encoding="utf-8-sig") as f:
            return cls({(r["month"], r["currency"].upper()): float(r["gbp_per_unit"]) for r in csv.DictReader(f)})

    def rate(self, currency: str, on: date) -> float:
        currency = currency.upper()
        if currency == "GBP":
            return 1.0
        try:
            return self.rates[(on.strftime("%Y-%m"), currency)]
        except KeyError:
            raise KeyError(f"no {currency} rate for {on:%Y-%m}") from None

    def to_gbp(self, amount: float, currency: str, on: date) -> float:
        return round(amount * self.rate(currency, on), 2)
