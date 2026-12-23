# VouchLens AI

VouchLens AI vouches expenses. Give it a ledger and a folder of invoices, and for each ledger line it finds the
document behind the expense, checks supplier, amount, tax, currency, period and customer, and shows the exact
words it relied on. A person agrees or overrides. Nothing is final until they do.

**[See the recorded demo](https://mavimatics.github.io/vouchlens-ai/)**: an agent run on invented data, with nothing to install.

It has two engines that share the same checks, screen and scoring:

- **Rules**: label parsing, OCR, reference matching and arithmetic. No model calls.
- **Agent**: a model reads the documents and investigates each line with tools. Claude and OpenAI models both work.

All companies and documents in this repository are invented.

## Results

Each test set has 98 ledger lines, 36 of them with a planted error, and 97 documents (15 poor scans).
Ranges are 95% Wilson intervals.

| | Errors caught | Named correctly | False alarms on good lines |
|---|---|---|---|
| Rules, familiar layouts | 36/36 (90 to 100%) | 35/36 | 4/62, 6.5% (3 to 15%) |
| Rules, unseen layouts | 36/36 (90 to 100%) | 6/36 | 58/62, 93.5% (85 to 97%) |

The rules never clear a bad line, but on layouts they were not written for they reject almost everything, which
hands the whole job back to the auditor.

The agent has been run on two smaller sets of 23 lines each, 9 of them with errors, using GPT-6.2 Sol at medium
effort (December 2026). The rules ran on the same lines.

| | Errors caught | Named correctly | False alarms on good lines | Cost |
|---|---|---|---|---|
| Agent, unseen layouts | 9/9 (70 to 100%) | 9/9 | 0/14 (0 to 22%) | $0.60 |
| Rules, unseen layouts | 9/9 (70 to 100%) | 1/9 | 13/14 (69 to 99%) | free |
| Agent, `dev` layouts | 9/9 (70 to 100%) | 9/9 | 0/14 (0 to 22%) | $0.63 |
| Rules, `dev` layouts | 9/9 (70 to 100%) | 9/9 | 1/14 (1 to 31%) | free |

On unseen layouts the agent made far fewer false alarms, and that gap is too large to be chance. On layouts the
rules know, there is no real difference, and the rules are free. The full 98-line sets have not been run with the agent.

### How far to trust these numbers

- One author wrote the generator, the rules and the prompts, so real invoices will be harder than these.
- The rules were frozen in the first commit, before the unseen layouts were written. Tune on `dev` only.
- Each agent set was run once, and most scenarios appear in it once. No misses in 23 lines is not a claim of none.
- "Unseen" is an extreme case: every supplier except the receipts is new. A real client is a mixture.
- "Caught" counts anything not cleared, so referring every line to a person scores 100%. Read it with false alarms.

## Run it

`vouchlens demo` opens on the recorded agent run from the unseen-layout test, so it can be explored without an API key.
The recording is checked against the documents each time it is first loaded.

`vouchlens site <folder>` writes that recording as plain files, which is how the public demo is hosted: no server, no key.

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and, for scans in the rules engine, Tesseract
(`brew install tesseract` or `apt install tesseract-ocr`).

```bash
uv sync
uv run vouchlens demo                        # http://127.0.0.1:8000, API docs at /docs
uv run vouchlens evaluate --engine rules     # free, under a minute
uv run pytest
```

"Run agent" in the app asks for your own Claude or OpenAI key, and that account pays for the run. The app never uses a
key saved on the machine. The commands below do, because you start them yourself. With Claude, the default:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run vouchlens evaluate --engine agent --set dev --scale 0.1 --budget 1   # small trial
uv run vouchlens evaluate --engine agent --budget 5                         # both test sets, $5 cap each
```

With OpenAI, set `OPENAI_API_KEY` or save the key in `~/.config/vouchlens/openai_key`, then name the model:

```bash
uv run vouchlens evaluate --engine agent --model gpt-6.2-sol --set dev --scale 0.1 --budget 1
```

Models and prices are listed in `meter.py`. A model without a price is refused, because the cap depends on it.

## How the agent works

1. Each document is read once into an index card (issuer, dates, amounts) and cached.
2. Each ledger line gets its own investigation. The model can search the cards, open a document, search the
   ledger, convert currency, and submit a finding.
3. Code checks the finding. Cited documents must exist and have been opened, quotes must be on the page, and the
   amounts must add up. A finding that fails three times goes to a person as undecided.

The loop runs here and not in a hosted agent service, because the checks, spending cap and per-line accounting sit
inside it. `providers.py` is the only file that knows which model company is on the other end.

| Risk | What happens |
|---|---|
| Invented quote or amount | Rejected by `verify.py`. Quotes on scans that OCR cannot confirm are marked for checking by eye. |
| Instructions hidden in an invoice | The prompt treats document text as evidence only, and test invoices contain such text. |
| Runaway cost | New calls stop at the cap. Calls in flight finish, so it can be passed by one request per worker. |
| Service failure or refusal | The line is marked undecided, never cleared. |
| A visitor spending the owner's credit | "Run agent" needs the visitor's own key. The server never falls back to a key saved on the machine. |
| A visitor's key leaking | It is held in memory for one run, and is never stored, logged or shown. The page refuses keys without https, except on your own machine. |
| Another website triggering a run | Cross-site requests are refused. |

Every call's cost, tokens, time and failure is stored and shown at `/api/metrics`. Reviews are an append-only log.

## Limits

- There is no login. It listens on your machine only by default. The Docker image starts read-only, where
  the run buttons are hidden and the server refuses runs.
- Running the agent sends documents to Anthropic or OpenAI. OpenAI requests are sent with storage turned off. Do not use client data without permission to do so.
- The default model, Claude Opus 5.6, requires 30-day data retention.
- It covers expense vouching only. It does not look for costs missing from the ledger.

## Licence

MIT. See [LICENSE](LICENSE).
