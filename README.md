# Pravar.AI — Market Signal to Portfolio Recommendation Agent

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-FF4B4B?logo=streamlit&logoColor=white)
![Anthropic](https://img.shields.io/badge/Anthropic-Claude_Sonnet_4.6-191919?logo=anthropic&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange)
![LangSmith](https://img.shields.io/badge/LangSmith-Observability-1C3C3C?logo=langchain&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph_Traversal-blue)
![Docker](https://img.shields.io/badge/Docker-Containerised-2496ED?logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI/CD-2088FF?logo=githubactions&logoColor=white)

---

## What This Is

Pravar.AI is a Wealth Management OS for Relationship Managers (RMs). It monitors live market signals, analyses the impact of breaking news on client portfolios, and surfaces actionable recommendations — all within seconds of a market event occurring.

The system answers two questions an RM faces every morning:

> *"Which of my clients are exposed to today's market event?"*
> *"What should I tell them and what should I recommend?"*

---

## Live Demo

| Component | URL |
|---|---|
| Streamlit Dashboard | _Coming after GCP deployment_ |
| FastAPI Backend | _Coming after GCP deployment_ |
| LangSmith Traces | [smith.langchain.com — pravar-ai project](https://smith.langchain.com) |
| GitHub Repository | [github.com/PravirSinha/pravar-ai](https://github.com/PravirSinha/pravar-ai) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        STREAMLIT UI (Port 8502)                     │
│  Left Pane          │  Middle Pane           │  Right Pane          │
│  Navigation         │  Market News Feed      │  Live Signals        │
│  Client List        │  Impact Analysis       │  Alert Settings      │
│                     │  Portfolio Copilot     │  Upcoming Events     │
└─────────────────────┴────────────┬───────────┴──────────────────────┘
                                   │ HTTP
                    ┌──────────────▼──────────────┐
                    │    FastAPI Backend (8000)    │
                    │  /events  /impact  /copilot  │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │      Agent Orchestrator      │
                    │   (agent/orchestrator.py)    │
                    │   Claude Sonnet 4.6 + MCP    │
                    └──────┬───────────────┬───────┘
                           │               │
          ┌────────────────▼──┐     ┌──────▼────────────────┐
          │   7 MCP Tools     │     │  Core Data Layer      │
          │   (FastMCP)       │     │                       │
          │                   │     │  NetworkX Graph       │
          │ fetch_market_news │     │  (Sector→Fund→        │
          │ extract_sectors   │     │   Investor)           │
          │ traverse_graph    │     │                       │
          │ get_cio_outlook   │     │  ChromaDB             │
          │ get_portfolio     │     │  (CIO Outlook RAG)    │
          │ get_products      │     │                       │
          │ generate_rm_card  │     │  Pandas DataFrames    │
          └────────────────────     │  (Portfolios/Products)│
                                    └───────────────────────┘
                           │
          ┌────────────────▼──────────────────────┐
          │            Observability              │
          │         LangSmith Tracing             │
          │   Latency · Tokens · Cost · Errors    │
          └───────────────────────────────────────┘
```

---

## Pipeline: Market Event to RM Recommendation

When an RM clicks **Analyse** on a news article, the following pipeline executes:

### Stage 1 — News Fetching and Filtering (3-stage pipeline)

```
NewsAPI /everything endpoint
  National sources: business-standard.com, moneycontrol.com, financialexpress.com
  Global sources:   apnews.com, theguardian.com, bbc.co.uk
  Window:           Last 7 days, sorted by recency
         │
         ▼
Stage 1: Hard Exclude Keywords (free, instant)
  Removes: sports, celebrity, lifestyle, personal finance
  Example excluded: "Mumbai couple saves money" → OUT
  Example included: "RBI cuts repo rate" → PASSES
         │
         ▼
Stage 2: Sentence Transformers Similarity (free, local, ~0.1s per article)
  Model: all-MiniLM-L6-v2 (loaded at startup, singleton pattern)
  Compare each article title against 25 golden market news examples
  Threshold: cosine similarity ≥ 0.35
  Example: "Oil price falls near Iran war" → score 0.72 → INCLUDE
  Example: "Goldco IRA company list" → score 0.34 → EXCLUDE
         │
         ▼
Stage 3: Haiku Classification (cheap LLM, ~0.3s per article)
  Model: claude-haiku-4-5-20251001 ($0.25/1M input tokens)
  Prompt: "Is this relevant to Indian financial markets and portfolio 
           management? YES or NO only."
  Only articles passing Stage 2 reach Stage 3 — reduces cost by ~70%
  Results cached for 30 minutes — ST+Haiku runs once per half-hour
```

**Why 3 stages instead of just Haiku?**
Keywords filter obvious noise for free. Sentence transformers catch semantic irrelevance (an article can be about "gold" but be lifestyle content). Haiku makes the final call on borderline cases. Running Haiku on all articles would cost ~$0.003 per page load — the two pre-filters reduce this to ~$0.001 while improving accuracy.

---

### Stage 2 — Event to Sector Extraction (Tool 2: extract_event_sectors)

```
Article title + description
         │
         ▼
Hybrid sector extraction:
  Step 1: Keyword map (instant, free)
    "RBI" → Financial Services, Government Securities
    "IT" + "tariff" → Information Technology
    Confidence score calculated by keyword density
    
  Step 2: If confidence < 80% → Claude Haiku fallback
    Haiku classifies which sectors are affected
    Returns direct_sectors + second_order_sectors
    
  Returns:
    direct_sectors:       ["Financial Services", "Government Securities"]
    second_order_sectors: ["Infrastructure", "Real Estate", "Capital Goods"]
    direction:            "bearish" | "bullish" | "mixed"
    severity:             "high" | "medium" | "low"
    confidence:           0.88
```

**Design decision:** Keyword extraction for 80%+ of news events eliminates unnecessary LLM calls. A rate cut news always hits Financial Services and Government Securities — no LLM needed. The Haiku fallback handles novel events like geopolitical shocks where keyword mapping is insufficient.

---

### Stage 3 — Graph Traversal (Tool 3: traverse_portfolio_graph)

```
Affected sectors (direct + second_order)
         │
         ▼
NetworkX directed graph traversal:
  
  Nodes: Sectors → Funds → Investors
  Edges: sector_holds_fund (weight = sector allocation %)
         investor_holds_fund (weight = portfolio weight %)
  
  For each affected sector:
    → Find all funds with exposure to that sector
    → Find all investors holding those funds
    → Calculate proportional exposure:
       exposure% = holding_weight × (matching_sectors / total_fund_sectors)
  
  Tag each holding as:
    direct:       fund's primary sector matches direct_sectors
    second_order: fund's primary sector matches second_order_sectors
  
  Returns: ranked list of investors by total exposure %
```

**Why NetworkX and not Neo4j?**
With 15 investors, 20 funds, and 12 sectors, a full graph database would be architectural overkill. NetworkX handles deterministic multi-hop traversal in memory with zero infrastructure cost. The graph is rebuilt at startup from CSV data in ~50ms. If investor count scales to 10,000+, the migration path is Neo4j or Google Spanner Graph for true GraphRAG with embedding-based fuzzy traversal.

**Why not GraphRAG?**
GraphRAG uses embeddings for fuzzy graph search — useful when you cannot predict query patterns. Portfolio impact analysis is deterministic: a rate cut always affects Government Securities funds. Keyword-to-sector-to-fund-to-investor is a known traversal path. NetworkX gives us full control and zero latency overhead.

---

### Stage 4 — CIO Outlook RAG (Tool 4: get_cio_outlook)

```
Investor's current sectors
         │
         ▼
ChromaDB vector search:
  Document: Synthesised CIO Outlook (monthly house view)
  Embedding model: all-MiniLM-L6-v2
  Query: sector names as natural language
  Returns: top-3 relevant CIO view excerpts
  
Example CIO view returned for IT sector query:
  "The Investment Committee maintains a bullish stance on 
   Indian IT services. Despite short-term headwinds from 
   US tariff uncertainty, long-term demand for AI-enabled 
   services remains strong. Overweight recommended for 
   aggressive and moderate risk profiles."

This view is injected into the Copilot system prompt.
```

**How CIO outlook affects recommendations:**
When an RM opens Copilot after an IT sector sell-off, the system sees the CIO is bullish on IT long-term. The recommendation might be:

> "Despite today's 2.8% fall triggered by US tariff fears, the CIO house view remains bullish on Indian IT services. For Vikram Sharma (Aggressive, ₹30L, 45% IT exposure), this could be a buying opportunity. Consider SBI Technology Opportunities Fund from the eligible product universe. Talking point: short-term volatility in fundamentally strong sector."

If the CIO were bearish on IT, the same sell-off would generate a reduce/exit recommendation. The CIO outlook document is synthesised for this assignment — in production it would be a live monthly PDF ingested into ChromaDB on publication.

---

### Stage 5 — Portfolio Copilot

The Copilot is a Claude Sonnet 4.6 conversation with rich context injection:

```
System prompt contains:
  - COPILOT_SYSTEM_PROMPT (RM assistant persona)
  - Investor profile (age, risk, life stage, holdings, weights)
  - Eligible product universe (risk-filtered from product catalogue)
  - CIO house views for investor's sectors
  - Instruction: give immediate structured recommendation,
    do NOT ask follow-up questions

Response format enforced:
  IMPACT SUMMARY
  PORTFOLIO EXPOSURE  
  RECOMMENDED ACTION (funds from eligible_products only)
  CLIENT TALKING POINTS
```

**Why Copilot instead of auto-generating recommendation cards?**
Auto-generating a recommendation for every news article would mean 7 Claude Sonnet calls per page load (~$0.10 per load). With 50 daily active RMs this becomes $5/day just for page loads. The Copilot model — triggered only when the RM deliberately opens it for a specific investor — reduces this to 2-5 calls per RM per day. It also produces better recommendations because the RM can provide additional context ("client is planning a house purchase in 6 months").

---

## Why Anthropic Claude over OpenAI GPT

The project initially used OpenAI GPT-4o. The migration to Anthropic Claude Sonnet was driven by two factors:

**1. FastMCP native compatibility:**
FastMCP implements the Model Context Protocol which is an Anthropic-originated standard. The tool-use format — how tools are defined, called, and results returned — maps directly to Anthropic's native tool_use content blocks. With OpenAI, tool calling required an adapter layer that caused schema validation errors when MCP tool results were passed back into the conversation. With Anthropic, MCP tools work natively without any translation layer.

**2. Extended thinking and instruction following:**
Claude Sonnet's ability to follow structured output instructions (returning exactly `direct_sectors` and `second_order_sectors` as separate arrays, maintaining confidence scores within bounds) was more reliable than GPT-4o for the constrained extraction tasks in this pipeline.

---

## 7 MCP Tools

| Tool | Purpose | LLM Call? | Latency |
|---|---|---|---|
| `fetch_market_news` | NewsAPI + yfinance price signals + upcoming events | Haiku (per article) | 2-4s |
| `extract_event_sectors` | Map event to direct + 2nd order sectors | Haiku if confidence <80% | 0.1-1s |
| `traverse_portfolio_graph` | NetworkX multi-hop traversal | None | <50ms |
| `get_cio_outlook` | ChromaDB vector search on house views | None | <100ms |
| `get_portfolio` | Investor lookup from CSV | None | <10ms |
| `get_product_universe` | Risk-filtered product catalogue | None | <10ms |
| `generate_rm_card` | Structured recommendation summary | Claude Sonnet | 2-5s |

**5 of 7 tools make zero LLM calls** — pure data operations. This keeps the pipeline cost-efficient and latency low. The two LLM calls (sector extraction + recommendation) are the only places where intelligence is needed that cannot be deterministically computed.

---

## Data Sources

### National Market News
- **Source:** NewsAPI `/v2/everything`
- **Domains:** `business-standard.com`, `moneycontrol.com`, `financialexpress.com`
- **Limitation:** NewsAPI free tier. Top-headlines endpoint returns 0 results for India business category on free plan.

### Global Macro News
- **Intended sources:** `reuters.com`, `ft.com` (premium publications)
- **Current sources:** `apnews.com`, `theguardian.com`, `bbc.co.uk`
- **Production upgrade:** NewsAPI paid tier ($449/month) or Reuters Connect API

### Price Signals (yfinance)
- **Indices:** Nifty 50, Sensex, Nifty Bank, Nifty IT, Nifty Pharma, Gold, Crude Oil, USD/INR
- **Alert threshold:** 1.5% intraday move
- **Limitation:** Yahoo Finance rate limits on free tier. Production would use NSE WebSocket or Bloomberg Terminal API.

### Upcoming Events Calendar
- **RBI MPC dates:** Hardcoded from official RBI FY2026-27 calendar announcement
- **US Fed FOMC dates:** Hardcoded from Federal Reserve official schedule
- **NSE F&O expiry:** Calculated deterministically (last Thursday of month)
- **Economic releases:** CPI, GDP hardcoded from MOSPI schedule
- **Production upgrade:** RBI RSS feed (currently returns malformed XML intermittently)

### CIO Outlook
- **Current:** Synthesised document created for this assignment
- **Production:** Monthly PDF from investment team, auto-ingested into ChromaDB on publish via a document change webhook

### Portfolio and Product Data
- **`data/sample_portfolios.csv`:** 15 sample investors across 3 risk profiles
- **`data/product_catalogue.csv`:** 25 mutual funds with sector mappings and risk ratings
- **Production:** Integration with portfolio management system (Finacle/Wealth Spectrum) via API

---

## Guardrails (3 Layers)

```
Layer 1 — Input Validation (agent/guardrails.py)
  Checks if event text contains recognisable financial keywords
  If not → passes through with "low confidence" flag
  Prevents: "Who won the cricket match?" triggering portfolio analysis

Layer 2 — Mid-Pipeline Product Universe Check
  After sector extraction, validates that recommended funds
  exist in the eligible_products list for that investor's risk profile
  Prevents: Recommending aggressive equity funds to conservative investors

Layer 3 — Output Field Validation
  Validates that response contains required fields:
  affected_investors, exposure_pct, affected_holdings
  Prevents: Partial or malformed responses reaching the UI
```

---

## Evaluation Framework

### Unit Tests (evals/unit_tests.py)
20 assertion-based tests covering:
- Sector extraction accuracy on known events
- Graph traversal correctness (known investor-fund-sector mappings)
- Exposure calculation precision (proportional weighting formula)
- Guardrail trigger/pass behaviour
- API endpoint response schemas

### Golden Dataset (data/golden_dataset.json)
12 hand-crafted examples with:
- Input: market event description
- Expected output: affected sectors, affected investors, exposure ranges
- Used as ground truth for CI evaluation runs

### LLM-as-Judge (evals/llm_judge.py)
5-dimension rubric evaluated by Claude Sonnet:
1. **Relevance** — does the recommendation address the actual event?
2. **Accuracy** — are cited exposure percentages correct?
3. **Suitability** — are recommended funds appropriate for the risk profile?
4. **Actionability** — does the RM have clear next steps?
5. **CIO Alignment** — does the recommendation respect house views?

Score: 1-5 per dimension. Threshold for CI pass: average ≥ 3.5.

### CI/CD Integration Plan
```
GitHub Actions (on push to main):
  Step 1: Run unit_tests.py (fast, deterministic)
          Pass threshold: 18/20 assertions
  
  Step 2: Run golden_dataset evaluation
          Pass threshold: 10/12 examples within expected ranges
  
  Step 3: Run llm_judge.py on 3 sample events (integration test)
          Pass threshold: average score ≥ 3.5/5
  
  Step 4: If all pass → CD workflow triggers Cloud Run deployment
          If any fail → deployment blocked, Slack alert sent

Note: Evals framework is fully written. Golden dataset created.
CI/CD workflows written (.github/workflows/ci.yml, cd.yml).
Due to time constraints, the CI/CD pipeline has not been run 
end-to-end yet — this is planned for Phase 2.
```

---

## Observability — LangSmith

Every pipeline execution is traced in LangSmith under project `pravar-ai`:

```
Trace: process_market_event
  ├── extract_event_sectors (0.1-1.2s)
  ├── traverse_portfolio_graph (0.02-0.05s)
  ├── get_cio_outlook (0.05-0.1s)
  └── Total: 2-7s end-to-end

Trace: copilot_chat
  ├── get_portfolio (0.01s)
  ├── filter_products (0.01s)
  ├── get_cio_outlook (0.05s)
  └── Claude Sonnet response (2-5s)
```

**Cost tracking:** Model pricing configured in LangSmith settings:
- claude-sonnet-4-6: $3/1M input, $15/1M output
- claude-haiku-4-5: $0.25/1M input, $1.25/1M output

Typical cost per impact analysis: ~$0.003
Typical cost per Copilot conversation: ~$0.02

---

## Project Structure

```
pravar-ai/
├── agent/
│   ├── orchestrator.py      # Main pipeline + Copilot logic
│   ├── guardrails.py        # 3-layer validation
│   └── prompts.py           # System prompts
├── api/
│   ├── main.py              # FastAPI endpoints
│   ├── models.py            # Pydantic request/response models
│   └── dependencies.py      # Singleton VectorStore
├── core/
│   ├── data_loader.py       # CSV portfolio/product loading
│   ├── graph_builder.py     # NetworkX graph construction + traversal
│   └── vector_store.py      # ChromaDB singleton
├── mcp_server/
│   └── tools.py             # 7 FastMCP tools
├── evals/
│   ├── unit_tests.py        # 20 assertion tests
│   ├── llm_judge.py         # 5-dimension LLM evaluator
│   └── eval_runner.py       # CI orchestrator
├── data/
│   ├── sample_portfolios.csv
│   ├── product_catalogue.csv
│   ├── cio_outlook.txt      # Synthesised CIO house view
│   └── golden_dataset.json  # 12 eval examples
├── ui/
│   └── app.py               # Streamlit dashboard
├── .github/
│   └── workflows/
│       ├── ci.yml           # Eval suite on every push
│       └── cd.yml           # Deploy to Cloud Run if CI passes
├── Dockerfile
├── requirements.txt
├── config.py
└── .env.example
```

---

## Local Setup

```bash
# Clone
git clone https://github.com/PravirSinha/pravar-ai.git
cd pravar-ai

# Environment
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Configure
cp .env.example .env
# Add: ANTHROPIC_API_KEY, NEWS_API_KEY, LANGSMITH_API_KEY

# Run backend
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Run frontend (separate terminal)
streamlit run ui/app.py --server.port 8502
```

---

## Key Design Decisions and Trade-offs

| Decision | Choice | Rationale | Production Alternative |
|---|---|---|---|
| Agent framework | Single orchestrator, no LangGraph | Simpler debugging, sequential pipeline fits the use case | LangGraph for parallel tool calls if latency matters |
| Graph database | NetworkX (in-memory) | Zero infra cost, 15 investors fits easily in memory | Neo4j or Google Spanner Graph at scale |
| Vector store | ChromaDB (local) | No cloud dependency, fast startup | Pinecone or Vertex AI Vector Search |
| News filtering | 3-stage: keyword + ST + Haiku | Progressive cost reduction, high accuracy | Dedicated ML classifier trained on financial news |
| Recommendation | On-demand Copilot | Reduces LLM calls vs per-article generation | Batch pre-generate for top 5 most exposed investors |
| Model choice | Claude Sonnet 4.6 | Native FastMCP compatibility, reliable structured output | GPT-4o with tool-use adapter |
| News sources | Business Standard, Moneycontrol | Free tier accessible, high signal-to-noise | Bloomberg API, Reuters Connect |

---

## Phase 2 Roadmap

### Infrastructure
- Full GCP Cloud Run deployment with auto-scaling
- Complete CI/CD pipeline activation — unit tests → golden dataset eval → LLM judge → deploy
- Artifact Registry for versioned Docker images
- Cloud SQL PostgreSQL replacing CSV data layer
- Redis caching for news and graph queries

### Data Sources
- NSE/BSE WebSocket for real-time price feeds (replace yfinance)
- AMFI NAV API for daily mutual fund NAV updates
- RBI RSS feed integration (when reliable)
- Bloomberg Terminal API or Reuters Connect for global news
- CIO Outlook PDF auto-ingestion pipeline on document publish

### Intelligence Upgrades
- Neo4j or Google Spanner Graph for true GraphRAG at scale
- LLM-as-judge eval running automatically in CI on every deployment
- Fine-tuned sector classifier replacing keyword + Haiku hybrid
- Portfolio rebalancing suggestions using optimisation models

### RM Experience
- Email alerts to RM when client exposure exceeds threshold
- WhatsApp Business API integration for client-facing message dispatch
- RM authentication with role-based access (Junior RM vs Senior RM)
- Pre-generated recommendation summaries for top 5 exposed investors (batch nightly)
- Mobile-responsive UI

### Compliance and Audit
- Full audit trail of recommendations in PostgreSQL
- Compliance flag if recommendation deviates from CIO house view
- SEBI suitability check layer before any recommendation is shown

---

## Assumptions

1. **Exposure calculation:** `exposure% = holding_weight × (matching_sectors / total_fund_sectors)`. Equal weights assumed within fund sectors unless actual sector allocation data is available.
2. **CIO Outlook:** Synthesised document. In production this would be a live monthly document from the investment team.
3. **Product universe:** 25 funds in product catalogue. Risk ceiling enforced — Conservative investors only see Debt/Liquid funds.
4. **Portfolio data:** 15 sample investors with realistic AUM distribution (₹8L to ₹60L).
5. **Event direction:** Sector classification into bullish/bearish/mixed is model-generated and should be reviewed by compliance before client communication.

---

## Author

**Pravir Sinha** — AI Solutions Architect  
Portfolio: [pravirsinha.github.io](https://pravirsinha.github.io)  
Built as technical assignment for Pravar.AI Agentic Engineer role.
