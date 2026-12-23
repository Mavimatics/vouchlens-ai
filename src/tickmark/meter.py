"""Cost, token and latency accounting for every model call, with a hard spending cap."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

# USD per million tokens: input, output, cache read, cache write (5 minutes).
# Checked December 2026 against platform.claude.com pricing. Update when you change model.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10, 2.50),
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Call:
    at: float
    kind: str  # "extract" or "vouch"
    subject: str  # document or ledger line
    model: str
    seconds: float
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""


class Meter:
    """Calls are refused once the cap is reached. Requests already in flight still finish, so
    the final figure can pass the cap by up to one request per worker."""

    def __init__(self, budget_usd: float, on_call: Callable[[dict], None] | None = None):
        self.budget_usd, self.on_call = budget_usd, on_call
        self.calls: list[Call] = []
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        with self._lock:
            return sum(c.cost_usd for c in self.calls)

    def cost_of(self, subject: str) -> float:
        with self._lock:
            return round(sum(c.cost_usd for c in self.calls if c.subject == subject), 6)

    def measure(self, kind: str, subject: str, model: str, send):
        if self.spent >= self.budget_usd:
            raise BudgetExceeded(f"the ${self.budget_usd:.2f} budget for this run is used up")
        t, at = time.perf_counter(), time.time()
        try:
            r = send()
        except Exception as e:
            self._add(Call(at, kind, subject, model, time.perf_counter() - t, "error", error=type(e).__name__))
            raise
        u = r.usage
        read, write = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        # A refused request can be answered by another model; price it as that model if we know it.
        p = PRICES.get(r.model, PRICES[model])
        cost = (u.input_tokens * p[0] + u.output_tokens * p[1] + read * p[2] + write * p[3]) / 1e6
        self._add(
            Call(
                at,
                kind,
                subject,
                r.model,
                time.perf_counter() - t,
                r.stop_reason or "",
                u.input_tokens,
                u.output_tokens,
                read,
                write,
                cost,
            )
        )
        return r

    def _add(self, call: Call):
        with self._lock:
            self.calls.append(call)
        if self.on_call:
            self.on_call(asdict(call))
