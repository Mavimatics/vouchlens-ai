# Tickmark

Tickmark vouches expenses. Give it a ledger and a folder of invoices, and for each ledger line it finds the
document behind the expense, checks supplier, amount, tax, currency, period and customer, and shows the exact
words it relied on. A person agrees or overrides. Nothing is final until they do.

It has two engines that share the same checks, screen and scoring:

- **Rules**: label parsing, OCR, reference matching and arithmetic. No model calls.
- **Agent**: Claude reads the documents and investigates each line with tools.

All companies and documents in this repository are invented.

## Results

Each test set has 98 ledger lines, 36 of them with a planted error, and 97 documents (15 poor scans).
Ranges are 95% Wilson intervals.

| | Errors caught | Named correctly | False alarms on good lines |
|---|---|---|---|
| Rules, familiar layouts | 36/36 (90 to 100%) | 35/36 | 4/62, 6.5% (3 to 15%) |
| Rules, unseen layouts | 36/36 (90 to 100%) | 6/36 | 58/62, 93.5% (85 to 97%) |
| Agent, both sets | not measured yet | | |

The rules never clear a bad line, but on layouts they were not written for they reject almost everything, which
hands the whole job back to the auditor. Whether the agent does better is the question this project is set up to
answer. Its row stays empty until it has been run.

### How far to trust these numbers

- One author wrote the generator, the rules and the prompts, so real invoices will be harder than these.
- The rules were frozen in the first commit, before the unseen layouts were written. Tune on `dev` only.
- "Unseen" is an extreme case: every supplier except the receipts is new. A real client is a mixture.
- "Caught" counts anything not cleared, so referring every line to a person scores 100%. Read it with false alarms.

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and, for scans in the rules engine, Tesseract
(`brew install tesseract` or `apt install tesseract-ocr`).

```bash
uv sync
uv run tickmark demo                        # http://127.0.0.1:8000, API docs at /docs
uv run tickmark evaluate --engine rules     # free, under a minute
uv run pytest
```

The agent needs Claude API access and costs money:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run tickmark evaluate --engine agent --set dev --scale 0.1 --budget 1   # small trial
uv run tickmark evaluate --engine agent --budget 5                         # both test sets, $5 cap each
```

## How the agent works

1. Each document is read once into an index card (issuer, dates, amounts) and cached.
2. Each ledger line gets its own investigation. The model can search the cards, open a document, search the
   ledger, convert currency, and submit a finding.
3. Code checks the finding. Cited documents must exist and have been opened, quotes must be on the page, and the
   amounts must add up. A finding that fails three times goes to a person as undecided.

The loop is written against the Messages API and not a hosted agent service, because the checks, spending cap and
per-line accounting sit inside it.

| Risk | What happens |
|---|---|
| Invented quote or amount | Rejected by `verify.py`. Quotes on scans that OCR cannot confirm are marked for checking by eye. |
| Instructions hidden in an invoice | The prompt treats document text as evidence only, and test invoices contain such text. |
| Runaway cost | New calls stop at the cap. Calls in flight finish, so it can be passed by one request per worker. |
| Service failure or refusal | The line is marked undecided, never cleared. |
| Another website triggering a paid run | Cross-site requests are refused. |

Every call's cost, tokens, time and failure is stored and shown at `/api/metrics`. Reviews are an append-only log.

## Limits

- There is no login. It listens on your machine only by default. The Docker image starts read-only.
- Running the agent sends documents to the Claude API. Do not use client data without permission to do so.
- The default model, Claude Opus 5.6, requires 30-day data retention.
- It covers expense vouching only. It does not look for costs missing from the ledger.
