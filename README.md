# Lead Enrichment Agent

Autonomous Python pipeline that crawls target company domains with headless Playwright, converts rendered DOMs into token-budgeted Markdown, navigates relevant subpages and external founder searches via a LangGraph state machine, and outputs strict Pydantic-validated company intelligence with per-domain token and cost tracking.

## Architecture

```text
Input Domains (CLI / JSON / Text File)
               |
               v
     +-------------------+
     |  Batch Pipeline   |  (bounded async concurrency + per-domain fault isolation)
     +-------------------+
               |
               v
     +-------------------+
     |  fetch_homepage   |  Playwright Chromium (blocks images/fonts/CSS) + httpx fallback
     +-------------------+  -> HTML cleaner strips scripts/SVGs/chrome, keeps emails & LinkedIn URLs
               |
               v
     +-------------------+
     |   router_decide   |  LangGraph LLM router selects next action within step/token budgets
     +-------------------+
       /       |       \
      v        v        v
fetch_subpage  search_leadership   extract_structured
(/about,       (DuckDuckGo /       (Pydantic JSON schema
 /company,      Tavily / SerpAPI    strict extraction)
 /contact,      for missing              |
 /pricing...)   LinkedIn URLs)           v
      \        /                 calibrate_output
       \      /                  (strip unverified URLs,
        v    v                    merge emails, ground score)
    (loop back to                        |
     router_decide)                      v
                               output.json & output.csv
```

## Key Capabilities

- **Dynamic Headless Browsing (`browser/fetcher.py`, `browser/discovery.py`):** Uses async Playwright Chromium with route-level blocking for images, media, fonts, and stylesheets. Discovers and ranks high-signal same-domain pages (`/about`, `/company`, `/team`, `/contact`, `/pricing`, `/sales`, `/support`) and falls back cleanly to `httpx` on render failures.
- **Context Pre-Processing & Token Budgeting (`processing/cleaner.py`):** Strips `<script>`, `<style>`, `<svg>`, iframes, cookie banners, hidden nodes, and repetitive navigation chrome. Extracts `mailto:` links and `linkedin.com/in/` profiles prior to chrome removal and enforces per-page and aggregate token limits.
- **Agentic Workflow (`agent/workflow.py`):** Built on LangGraph (`StateGraph`). The router iteratively decides whether to crawl another candidate subpage, run an external search for founder LinkedIn profiles, or synthesize final output under strict step, subpage, and context-token guardrails.
- **Structured Outputs Across Providers (`llm/client.py`, `schemas.py`):** Enforces Pydantic v2 schemas using native structured outputs or forced tool-calling across Gemini (`google-genai`), OpenAI, Anthropic, Groq, Together AI, and Ollama.
- **External Leadership Search (`search/providers.py`):** Plug-in adapters for DuckDuckGo (zero API key default), Tavily, and SerpAPI. Any LinkedIn URL returned by the LLM is cross-checked against actual crawled or searched evidence to prevent hallucinated links.
- **Per-Domain Cost Tracking (`llm/pricing.py`):** Tracks prompt tokens, completion tokens, LLM calls, elapsed duration, and estimated USD cost per domain and across the batch.
- **Resilience:** Gracefully handles 404s, timeouts, HTTP 403/429 bot blocks, transient LLM rate limits (exponential backoff with jitter), and unexpected per-domain errors without aborting remaining targets.

## Project Structure

```text
lead-enrichment-agent/
├── run.py
├── pyproject.toml
├── requirements.txt
├── .env.example
├── output.json
├── output.csv
├── src/lead_enricher/
│   ├── config.py
│   ├── schemas.py
│   ├── pipeline.py
│   ├── cli.py
│   ├── browser/
│   │   ├── discovery.py
│   │   └── fetcher.py
│   ├── processing/
│   │   └── cleaner.py
│   ├── search/
│   │   ├── base.py
│   │   └── providers.py
│   ├── llm/
│   │   ├── client.py
│   │   └── pricing.py
│   └── agent/
│       └── workflow.py
└── tests/
    ├── test_cleaner.py
    ├── test_discovery.py
    ├── test_pipeline.py
    ├── test_pricing.py
    ├── test_schemas.py
    └── test_workflow.py
```

## Local Setup

Requires Python 3.11+.

```bash
git clone https://github.com/shiv07-blip/lead-enrichment-agent.git
cd lead-enrichment-agent

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]"
playwright install chromium
```

Configure environment variables:

```bash
cp .env.example .env
```

Edit `.env` and set your chosen `LLM_PROVIDER`, `LLM_MODEL`, and matching API key (for example `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, or `LLM_PROVIDER=ollama` for a local model):

```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_api_key_here
SEARCH_PROVIDER=duckduckgo
```

Optional search keys:
- Set `SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY=...` to use Tavily.
- Set `SEARCH_PROVIDER=serpapi` and `SERPAPI_API_KEY=...` to use SerpAPI.
- Leave `SEARCH_PROVIDER=duckduckgo` for zero-key search, or set `none` to disable external search.

## Usage

Run against the default test domains (`postman.com`, `supabase.com`, `vapi.ai`):

```bash
python run.py
```

Pass custom domains or a file (`.txt` newline-separated or `.json` array):

```bash
python run.py --domains postman.com supabase.com vapi.ai --out-json output.json --out-csv output.csv
python run.py --domains-file domains.txt --provider openai --model gpt-4o-mini --concurrency 3
```

Useful flags:
- `--provider`: `gemini | openai | anthropic | groq | together | ollama`
- `--model`: model name override
- `--search-provider`: `duckduckgo | tavily | serpapi | none`
- `--max-subpages`: cap on subpages crawled per domain (default `4`)
- `--max-steps`: cap on LangGraph agent iterations per domain (default `6`)
- `--no-headless`: show Chromium window while crawling
- `--verbose`: enable debug logs

## Sample Run Results

Results included in `output.json` and `output.csv` (run with `gemini-3.5-flash-lite` + `duckduckgo`):

| Domain | Status | Confidence | Pages Visited | Contact Emails | Leadership Found | Tokens | Est. Cost (USD) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `postman.com` | success | 0.85 | 2 | 2 | 3 (LinkedIn not verified on-site) | 7,407 | $0.00089 |
| `supabase.com` | success | 0.95 | 3 | 5 | 4 (all with LinkedIn) | 8,385 | $0.00104 |
| `vapi.ai` | success | 0.85 | 4 | 0 | 2 (all with LinkedIn) | 10,537 | $0.00122 |

Total: 26,329 tokens, estimated cost **$0.00315**.

## Quality Checks & Tests

```bash
ruff check src tests run.py
ruff format --check src tests run.py
mypy src tests run.py
pytest -v
```
