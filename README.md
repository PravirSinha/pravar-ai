# Pravar.AI — Market Signal to Portfolio Recommendation Agent

An agentic AI platform that converts raw market events into personalised, compliance-checked recommendation cards for relationship managers at wealth management firms.

**Live demo:** _[deploy URL placeholder]_

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                             │
│   Tab 1: Alert Dashboard │ Tab 2: Portfolio Copilot │ Tab 3: Evals│
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTP (REST)
┌────────────────────────▼────────────────────────────────────────┐
│                      FastAPI (api/main.py)                       │
│  /events  /impact  /portfolios  /copilot  /evals/latest  /evals/run│
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│              Agent Orchestrator (agent/orchestrator.py)          │
│  process_market_event()  │  copilot_chat()                       │
│  LangSmith tracing on every LLM call                             │
└──────────┬───────────────────────────────────────┬──────────────┘
           │                                       │
┌──────────▼──────────┐                 ┌──────────▼──────────────┐
│  7 MCP Tools        │                 │  3 Guardrail Layers      │
│  (mcp_server/tools) │                 │  Input → Mid → Output    │
└──────────┬──────────┘                 └─────────────────────────┘
           │
    ┌──────┴──────────────────────┐
    │                             │
┌───▼────────────┐   ┌────────────▼──────────┐   ┌───────────────┐
│ networkx Graph │   │  chromadb VectorStore  │   │  OpenAI GPT-4o│
│ 15 investors   │   │  CIO Outlook (RAG)     │   │  (LLM calls)  │
│ 33 funds       │   │  all-MiniLM-L6-v2      │   └───────────────┘
└────────────────┘   └────────────────────────┘
```

The system uses a **single-agent multi-tool design**: one orchestrator agent drives the entire pipeline by calling 7 specialised MCP tools in sequence. This keeps the reasoning path auditable end-to-end in LangSmith, avoids multi-agent coordination overhead, and makes guardrail injection between tool calls straightforward. Tools are stateless — all portfolio graph and vector store state lives in module-level singletons initialised at startup.

---

## The 7 MCP Tools

| Tool | Purpose | When called |
|------|---------|-------------|
| `fetch_market_news` | Pull recent Indian market events via NewsAPI (or hardcoded fallback) | First — to get raw market signals |
| `extract_event_sectors` | LLM call to classify direct + second-order sector impacts, direction, severity | After news fetch |
| `traverse_portfolio_graph` | networkx graph traversal to find investors above exposure threshold | After sector extraction |
| `get_cio_outlook` | Semantic search over CIO note to retrieve house view for affected sectors | Before card generation |
| `get_portfolio` | Full holdings, weights, profile for a specific investor | Per investor in pipeline |
| `get_product_universe` | Compliance-filtered eligible fund list by risk profile and sector | Per investor, before card gen |
| `generate_rm_card` | LLM call to produce structured recommendation card; hard fund_id guardrail post-gen | Final step per investor |

---

## Agent Pipeline

`process_market_event(event_text)` runs these steps in order:

1. **Layer 1 Guardrail** — validate input text (length, financial keyword check)
2. **extract_event_sectors** — LLM classifies direct and second-order sectors, direction, severity
3. **traverse_portfolio_graph** — networkx traversal returns investors with exposure ≥ 15% to affected sectors
4. **get_cio_outlook** — ChromaDB semantic search retrieves CIO house view snippets for grounding
5. **Per investor loop:**
   - `get_portfolio` — fetch full investor profile and holdings
   - `get_product_universe` — get compliance-filtered eligible funds (risk ceiling + sector overlap)
   - `generate_rm_card` — LLM generates structured card, post-generation fund_id hard check
   - **Layer 2 Guardrail** — mid-pipeline check for risk violations, Conservative restrictions, redundancy
   - If violations: retry `generate_rm_card` once with violations appended to prompt
   - **Layer 3 Guardrail** — output field check (non-blocking, adds warnings to card)
6. Return all cards; errors per investor are logged and skipped (pipeline continues)

---

## Guardrails

**Layer 1 — Input** (`guardrail_input`): Rejects event text shorter than 20 chars or containing no financial keywords. Raises `ValueError` before any LLM call.

**Layer 2 — Mid-pipeline** (`guardrail_mid_pipeline`): Critical compliance layer.
- Fund must exist in approved `product_catalogue.csv`
- Fund risk grade must not exceed investor's risk ceiling (Conservative → Moderate max)
- Conservative investors cannot receive Small Cap or Sectoral fund recommendations
- Warns if investor already holds >25% in recommended fund

**Layer 3 — Output** (`guardrail_output`): Non-blocking structural check. Validates required fields, `rm_message` word count ≤ 150, recommendations ≤ 3, ISO timestamp format. Adds `_output_warnings` to card without blocking delivery.

---

## Eval Framework

**Unit tests** (`evals/unit_tests.py`): 8 assertions per card — required fields, fund_id existence (CRITICAL), valid action values, recommendation count, message word count, exposure range, ISO timestamp, no duplicate fund_ids. Threshold: 95% pass rate.

```bash
python -m evals.eval_runner
```

**LLM-as-judge** (`evals/llm_judge.py`): GPT-4o-mini scores each card on 5 dimensions (1–5):
- **Relevance** — does the card address the actual event and investor exposure?
- **Constraint** — are all funds from the eligible universe? (automatic fail if not)
- **Personalisation** — tailored to risk profile, age, life stage, actual holdings?
- **Actionability** — can RM act within 30 seconds?
- **Accuracy** — is exposure % and affected holdings data correct?

Threshold: avg score ≥ 4.0, zero constraint violations.

**Golden dataset** (`data/golden_dataset.json`): 12 hand-crafted examples covering normal flows, zero-exposure cases (GD011), and guardrail tests (GD012 — Conservative investor must not get small cap on a smallcap rally). CI runs the full eval on every push.

---

## LangSmith Observability

Every LLM call is wrapped with `@traceable` or inline tracing:

| Trace name | What it covers |
|------------|---------------|
| `process_market_event` | Parent span for the full pipeline |
| `extract_event_sectors` | Sector classification LLM call |
| `generate_rm_card` | Card generation LLM call per investor |
| `copilot_chat` | Full copilot conversation turn |
| `llm_judge` | Eval scoring call (tagged `eval`) |

Cost and latency visible per trace at [smith.langchain.com](https://smith.langchain.com). Project: `pravar-ai`.

---

## GraphRAG Note

At current scale (15 investors, 33 funds), networkx graph traversal is sufficient for multi-hop reasoning across portfolios, products, and CIO outlook. As data sources scale to include live broker feeds, Bloomberg events, and SEBI filings, the natural evolution is Neo4j-backed GraphRAG with embedding-based node similarity search replacing the current exact-match traversal.

---

## Setup — Local

```bash
# 1. Clone repo
git clone <repo-url> && cd pravar_ai

# 2. Configure environment
cp .env.example .env
# Edit .env — add OPENAI_API_KEY (required) and LANGSMITH_API_KEY (optional)

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start API server (Terminal 1)
uvicorn api.main:app --reload

# 5. Start Streamlit UI (Terminal 2)
streamlit run ui/app.py
```

Open `http://localhost:8501` for the UI. API docs at `http://localhost:8000/docs`.

---

## Setup — GCP Cloud Run

Required GitHub Secrets:

| Secret | Value |
|--------|-------|
| `GCP_PROJECT_ID` | Your GCP project ID |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | Workload Identity Federation provider path |
| `GCP_SERVICE_ACCOUNT` | Service account email with Cloud Run deploy rights |
| `OPENAI_API_KEY` | OpenAI API key |
| `LANGSMITH_API_KEY` | LangSmith API key (optional) |
| `NEWS_API_KEY` | NewsAPI key (optional) |

CD triggers automatically on `main` branch when CI passes. Push to `main` → CI runs eval → CD deploys to Cloud Run `asia-south1`.

**Streamlit:** Deploy `ui/app.py` to [Streamlit Community Cloud](https://streamlit.io/cloud). Set `BACKEND_URL` to your Cloud Run service URL.

---

## What I Would Do With More Time

- **Real-time feeds:** NSE/BSE websocket integration replacing NewsAPI polling for sub-second market signal ingestion
- **Persistent storage:** PostgreSQL replacing in-memory CSV loading — enables portfolio history, audit trail, and RM authentication
- **Neo4j GraphRAG:** Multi-source semantic graph with embedding-based traversal for novel event types not covered by the sector taxonomy
- **RM book filtering:** Per-RM authentication so each RM only sees their own client book
- **Push alerts:** WhatsApp/Slack webhooks for high-severity events (severity=high, exposure>30%) without RM needing to poll the dashboard

---

## Design Decision I Am Least Sure About

Tool 2 (`extract_event_sectors`) uses a GPT-4o LLM call to classify which sectors are directly and second-order impacted by a raw event text. This adds 1–2 seconds of latency and API cost per event, but handles novel, structurally unusual events (e.g. geopolitical shocks, new regulatory frameworks) that a precomputed correlation matrix would misclassify or miss entirely.

The alternative is a precomputed sector-keyword correlation matrix — faster, cheaper, and deterministic — but brittle for events that don't fit historical patterns. The current LLM-based approach prioritises accuracy over cost at this scale. At production volume (hundreds of events per day), a hybrid approach — keyword matcher as fast path, LLM fallback for low-confidence classifications — would be the right architecture.

---

## Assumptions and Limitations

### Exposure Calculation
Investor exposure to a market event is calculated as:
```
exposure_pct = Σ (holding_weight_pct × matching_sectors / total_fund_sectors)
```
This assumes equal sector weights within each fund.
Actual fund sector allocations (available in monthly factsheets from AMFI) would improve accuracy but were not available in the provided dataset.

### Exposure Threshold
Default threshold: 15% of portfolio exposure triggers inclusion in RM alerts.
Rationale: Below 15%, the event's impact on the investor's total returns is unlikely to be material enough to warrant RM action.
This threshold is configurable via `EXPOSURE_THRESHOLD_PCT` in `config.py`.

### CIO Outlook
CIO outlook document was synthesised as it was not provided in the assignment dataset.
In production this would be a live document updated monthly by the investment team, stored in a document management system and re-ingested on update.

### Market Signal Sources
NewsAPI used for qualitative news signals.
Hardcoded fallback events used for pre-loaded alerts on the dashboard.
In production: NSE/BSE WebSocket feeds for quantitative price signals, AMFI daily NAV feed for fund-level impact, RBI RSS for policy decisions.

### Product Universe
Only funds in `product_catalogue.csv` are ever recommended.
This constraint is enforced at three layers: Tool 6 (filter), Tool 7 post-generation check, and `guardrail_mid_pipeline` validation.


## Data Sources

### National Market News
- Source: NewsAPI `/v2/everything` endpoint
- Domains: `business-standard.com`, `moneycontrol.com`, `financialexpress.com`
- Query: Nifty, Sensex, RBI, SEBI, BSE, NSE, Indian market, rupee, FII
- Window: Last 7 days, sorted by recency

### Global Macro News
- Intended sources: `reuters.com`, `ft.com`
- Current sources: `apnews.com`, `theguardian.com`, `bbc.co.uk`
- Limitation: NewsAPI free tier does not index Reuters and FT.
  These are premium publications requiring NewsAPI paid tier ($449/month)
  or direct Reuters API / Bloomberg Terminal API access.
- Query: Federal Reserve, OPEC, crude oil, gold price, US economy,
  global markets, ECB, emerging markets, US tariff, inflation

### Price Signals (yfinance)
- Indices monitored: Nifty 50, Sensex, Nifty Bank, Nifty IT,
  Nifty Pharma, Gold, Crude Oil, USD/INR
- Trigger threshold: 1.5% move in either direction
- Limitation: Disabled on weekends when Indian markets are closed.
  Will activate automatically on trading days (Monday-Friday).

### Upcoming Market Events Calendar
- RBI MPC meeting dates: Hardcoded from official RBI FY2026-27 calendar
- US Fed FOMC dates: Hardcoded from Federal Reserve official schedule
- NSE F&O expiry: Calculated deterministically (last Thursday of month)
- Economic data releases: CPI, GDP dates hardcoded from MOSPI schedule
- Production upgrade: Could scrape RBI RSS feed when it becomes reliable.
  Current RBI RSS URL returns malformed XML intermittently.

### CIO Outlook
- Source: Synthesised document created for this assignment.
  In production this would be a live monthly document from the
  investment team, stored in a document management system and
  re-ingested on update via the chromadb vector store.
