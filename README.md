# fin-extract

A lightweight Python app for extracting structured financial data from **CSV, XLSX, and PDF** files (**P&L statements**, **Balance Sheets**, and **Bank/Card Statements**), with built-in **tool-calling self-correction**, **multi-model/multi-prompt eval benchmarking** (OpenAI, Gemini, Ollama), a self-contained **HTML report**, and a local **FastAPI Web UI**.

## Quickstart

```bash
uv sync
cp .env.example .env  # add OPENAI_API_KEY / GEMINI_API_KEY or configure OLLAMA_API_BASE

# Run tests
uv run pytest

# Extract a single document
uv run fin-extract extract data/eval_set/samples/q4_pnl.pdf --schema pnl --model gemini/gemini-2.5-flash --prompt v1_zero_shot --mode tool_assisted

# Run a benchmark matrix across models, prompts, and modes
uv run fin-extract eval configs/benchmark.yaml

# Launch the interactive local Web UI viewer
uv run fin-extract ui --port 8000
```
