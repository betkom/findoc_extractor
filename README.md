# fin-extract

A lightweight Python app for extracting structured financial data from **CSV, XLSX, and PDF** files (**P&L statements**, **Balance Sheets**, and **Bank/Card Statements**), with built-in **tool-calling self-correction**, **multi-model/multi-prompt eval benchmarking** (OpenRouter `:free`, OpenAI, Gemini, Groq, and Ollama via the official OpenAI SDK), a self-contained **HTML report**, and a local **FastAPI Web UI**.

## Setup

```bash
uv sync
cp .env.example .env
```

Add the API key for whichever provider you want to use in `.env` (gitignored). For free models via OpenRouter, set `OPENROUTER_API_KEY` (get a free key at [openrouter.ai/keys](https://openrouter.ai/keys)).

## Running the Benchmark with Free Models (OpenRouter)

1. **(Optional) Discover live `:free` models on OpenRouter** (no API key required):
   ```bash
   uv run fin-extract free-models --tools-only
   ```
2. **Edit `configs/benchmark_free.yaml`** with any `openrouter/<model-id>:free` models you want to compare (it uses `concurrency: 1` and automatic `429` retry backoff for free-tier rate limits).
3. **Run the benchmark matrix** across all models, prompts, and extraction modes (`single_shot` vs. `tool_assisted`):
   ```bash
   uv run fin-extract eval configs/benchmark_free.yaml
   ```
   Each run prints a leaderboard to the terminal and writes:
   - `runs/<run_id>/results.json` — full scores, diffs, and tool-call traces
   - `runs/<run_id>/report.html` — self-contained offline HTML report

4. **Inspect results in the interactive Web UI:**
   ```bash
   uv run fin-extract ui --port 8000
   ```
   Open **http://127.0.0.1:8000** to browse benchmark runs, compare runs side-by-side, inspect expected-vs-predicted field diffs, and view single extractions.

## Extracting a Single Document

```bash
# P&L (PDF)
uv run fin-extract extract data/eval_set/samples/q4_2025_pnl.pdf \
  --schema pnl \
  --model openrouter/meta/muse-ember-1.1:free \
  --prompt v2_accounting_rules \
  --mode tool_assisted

# Bank/card statement (CSV)
uv run fin-extract extract data/eval_set/samples/jan_2025_bank_statement.csv \
  --schema bank_statement \
  --model openrouter/meta/muse-ember-1.1:free

# Balance sheet (XLSX)
uv run fin-extract extract data/eval_set/samples/fy2025_balance_sheet.xlsx \
  --schema balance_sheet \
  --model openrouter/meta/muse-ember-1.1:free
```

Single extractions are automatically saved to `runs/extractions/` so you can inspect them in the Web UI. Use `--pdf-mode vision` for scanned PDFs with a vision-capable model, or `--output path/to/out.json` to write to a specific path.

## Comparing Runs & Adding Your Own Eval Documents

```bash
# Compare two historical benchmark runs in the terminal
uv run fin-extract compare runs/<run_a> runs/<run_b>

# List available schemas
uv run fin-extract schemas

# Run the test suite
uv run pytest
```

To add your own documents to the benchmark dataset, place the raw file in `data/eval_set/samples/`, add the verified ground-truth JSON in `data/eval_set/expected/`, and register both in `data/eval_set/manifest.json`.
