import json
import logging
from datetime import date, datetime, timedelta, timezone

import anthropic
import requests
from fastmcp import FastMCP
from langsmith import traceable

import config
from config import (
    ANTHROPIC_API_KEY,
    KNOWN_SECTORS,
    NEWS_API_KEY,
)
from core.data_loader import DataLoader
from core.graph_builder import GraphBuilder
from core.vector_store import VectorStore

import feedparser
import yfinance as yf
from dateutil.relativedelta import relativedelta

try:
    from sentence_transformers import SentenceTransformer, util as st_util
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False

logger = logging.getLogger(__name__)

INDIA_QUERY = (
    "Nifty OR Sensex OR RBI OR SEBI OR BSE OR NSE OR "
    "\"Indian market\" OR \"Indian economy\" OR "
    "\"Indian stocks\" OR rupee OR FII OR "
    "\"mutual fund\" OR \"interest rate India\""
)

INDIA_DOMAINS = "business-standard.com,moneycontrol.com,financialexpress.com"

GLOBAL_QUERY = (
    "\"Federal Reserve\" OR \"Fed rate\" OR OPEC OR "
    "\"crude oil\" OR \"gold price\" OR \"US economy\" OR "
    "\"global markets\" OR ECB OR \"emerging markets\" OR "
    "\"US tariff\" OR inflation OR \"interest rate\""
)

GLOBAL_DOMAINS = "apnews.com,theguardian.com,bbc.co.uk"

HARD_EXCLUDE = [
    "how to save", "loan emi", "credit score",
    "ppf withdrawal", "gold rate today", "silver rate today",
    "couple makes", "tax tips", "insurance tips",
    "sports", "cricket", "football", "baseball",
    "celebrity", "birthday", "movie", "entertainment",
]


def _hard_exclude(title: str) -> bool:
    return any(kw.lower() in title.lower() for kw in HARD_EXCLUDE)


GOLDEN_MARKET_NEWS = [
    "RBI cuts repo rate by 25 basis points",
    "Nifty falls 2 percent on FII selling",
    "Sensex rallies 500 points on strong earnings",
    "US Federal Reserve holds interest rates unchanged",
    "Infosys quarterly results beat analyst estimates",
    "SEBI tightens regulations for mutual funds",
    "Crude oil surges on OPEC production cut decision",
    "Indian rupee weakens against US dollar",
    "FII net buyers in Indian equity markets",
    "RBI monetary policy committee meeting outcome",
    "Nifty Bank index hits 52 week high",
    "Gold prices rise on global uncertainty",
    "India GDP growth rate quarterly data released",
    "Corporate earnings season results analysis",
    "Stock market rally on budget announcement",
    "Inflation data CPI WPI monthly release India",
    "Interest rate decision impact on bond markets",
    "Foreign portfolio investors equity debt flows",
    "NSE BSE trading session market analysis",
    "Mutual fund NAV performance sector rotation",
    "Iran war impact on oil prices global markets",
    "Middle East conflict crude oil supply disruption",
    "Geopolitical tension emerging market selloff",
    "US tariff impact on Indian exports IT sector",
    "Federal Reserve rate decision dollar index",
]

_st_model = None
_golden_embeddings = None


def _get_st_model():
    global _st_model, _golden_embeddings
    if _st_model is None:
        _st_model = SentenceTransformer("all-MiniLM-L6-v2")
        _golden_embeddings = _st_model.encode(GOLDEN_MARKET_NEWS, convert_to_tensor=True)
    return _st_model, _golden_embeddings


def _is_relevant_st(title: str, threshold: float = 0.35) -> bool:
    if not _ST_AVAILABLE:
        return True
    try:
        model, golden_emb = _get_st_model()
        title_emb = model.encode(title, convert_to_tensor=True)
        scores = st_util.cos_sim(title_emb, golden_emb)
        max_score = float(scores.max())
        print(f"ST score {max_score:.2f}: {title[:60]}")
        return max_score >= threshold
    except Exception as exc:
        print(f"ST filter error: {exc} — including by default")
        return True


async def _is_relevant_haiku(title: str, description: str) -> bool:
    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=5,
            messages=[{
                "role": "user",
                "content": (
                    f"Is this news relevant to Indian financial markets, "
                    f"portfolio management, or global macro events affecting "
                    f"Indian investments? Answer YES or NO only.\n\n"
                    f"Title: {title}\n"
                    f"Description: {description[:150]}"
                ),
            }],
        )
        answer = response.content[0].text.strip().upper()
        result = answer.startswith("YES")
        print(f"Haiku {'INCLUDE' if result else 'EXCLUDE'}: {title[:60]}")
        return result
    except Exception as exc:
        print(f"Haiku filter error: {exc} — including by default")
        return True


def _get_fallback_news() -> list[dict]:
    return [
        {
            "title": "RBI keeps repo rate unchanged at 5.25%, maintains neutral stance",
            "description": "MPC voted unanimously. Governor Malhotra cites global uncertainty and elevated crude prices. Domestic growth remains resilient at 6.9% GDP projection.",
            "source": "Economic Times",
            "published_at": "2026-06-05T10:30:00Z",
            "url": "https://economictimes.indiatimes.com",
            "tag": "national",
        },
        {
            "title": "Nifty IT falls 2.8% as US tariff fears trigger client spending freeze",
            "description": "TCS down 3.1%, Infosys down 2.9%. Three Fortune 500 clients signal project delays citing tariff uncertainty.",
            "source": "Mint",
            "published_at": "2026-04-10T09:15:00Z",
            "url": "https://livemint.com",
            "tag": "national",
        },
        {
            "title": "Iran launches drone assault near Strait of Hormuz amid US strikes",
            "description": "Geopolitical tensions escalate in Middle East. Brent crude surges 4% on supply disruption fears. Safe haven assets rally.",
            "source": "Reuters",
            "published_at": "2026-06-27T06:00:00Z",
            "url": "https://reuters.com",
            "tag": "global",
        },
        {
            "title": "US Fed holds rates at 3.5-3.75%, signals no cuts in 2026",
            "description": "New Fed chair Kevin Warsh maintains hawkish stance. Dollar strengthens. Emerging market currencies under pressure.",
            "source": "Reuters",
            "published_at": "2026-06-17T18:00:00Z",
            "url": "https://reuters.com",
            "tag": "global",
        },
        {
            "title": "Nifty Bank rallies 3.2% as RBI data shows NPA ratio at decade low",
            "description": "Credit growth 15.2% YoY. HDFC Bank up 3.8%, ICICI Bank up 3.1%.",
            "source": "Business Standard",
            "published_at": "2026-05-15T11:00:00Z",
            "url": "https://business-standard.com",
            "tag": "national",
        },
    ]


def _fetch_news(query: str, domains: str, tag: str) -> list[dict]:
    if not NEWS_API_KEY:
        return []
    try:
        from_date = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "domains": domains,
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": 20,
                "from": from_date,
                "apiKey": NEWS_API_KEY,
            },
            timeout=20,
        )
        data = response.json()
        print(f"{tag} news: status={data.get('status')} total={data.get('totalResults', 0)}")
        articles = []
        for article in data.get("articles", []):
            title = article.get("title", "")
            if not title or title == "[Removed]":
                continue
            if _hard_exclude(title):
                print(f"EXCLUDED: {title[:60]}")
                continue
            articles.append({
                "title": title,
                "description": (article.get("description") or "")[:300],
                "source": article.get("source", {}).get("name", ""),
                "published_at": article.get("publishedAt", ""),
                "url": article.get("url", ""),
                "tag": tag,
            })
        print(f"{tag} news after filter: {len(articles)} articles")
        return articles
    except Exception as exc:
        print(f"{tag} news fetch error: {exc}")
        return []


_news_cache: dict = {
    "articles": [],
    "fetched_at": None,
    "cache_ttl_minutes": 30,
}


def _fetch_combined_news() -> list[dict]:
    from datetime import datetime, timedelta
    now = datetime.utcnow()
    if (
        _news_cache["fetched_at"] is not None
        and _news_cache["articles"]
        and now - _news_cache["fetched_at"] < timedelta(minutes=_news_cache["cache_ttl_minutes"])
    ):
        print("Returning cached news")
        return _news_cache["articles"]

    india = _fetch_news(INDIA_QUERY, INDIA_DOMAINS, "national")
    global_news = _fetch_news(GLOBAL_QUERY, GLOBAL_DOMAINS, "global")

    combined = india + global_news

    if not combined:
        print("Both fetches empty — using fallback")
        return _get_fallback_news()

    # Stage 2: Sentence transformer filter
    st_filtered = []
    for article in combined:
        if _is_relevant_st(article["title"], threshold=0.35):
            st_filtered.append(article)
        else:
            print(f"ST EXCLUDED: {article['title'][:60]}")
    print(f"After ST filter: {len(st_filtered)} of {len(combined)} articles")

    # Stage 3: Haiku filter on remaining articles
    import asyncio
    import concurrent.futures

    haiku_filtered = []
    for article in st_filtered:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(
                        asyncio.run,
                        _is_relevant_haiku(article["title"], article.get("description", "")),
                    )
                    is_relevant = future.result(timeout=10)
            else:
                is_relevant = asyncio.run(
                    _is_relevant_haiku(article["title"], article.get("description", ""))
                )
            if is_relevant:
                haiku_filtered.append(article)
        except Exception as exc:
            print(f"Haiku check failed for '{article['title'][:40]}': {exc}")
            haiku_filtered.append(article)
    print(f"After Haiku filter: {len(haiku_filtered)} articles")
    combined = haiku_filtered

    if not combined:
        print("All articles filtered out — using fallback")
        return _get_fallback_news()

    combined = sorted(combined, key=lambda x: x.get("published_at", ""), reverse=True)
    print(f"Final combined total: {len(combined)} articles")
    _news_cache["articles"] = combined
    _news_cache["fetched_at"] = datetime.utcnow()
    return combined


# ---------------------------------------------------------------------------
# Keyword maps for deterministic sector extraction (Stage 1 of hybrid)
# ---------------------------------------------------------------------------

SECTOR_KEYWORD_MAP = {
    "Financial Services": [
        "RBI", "repo rate", "bank", "banking", "NBFC", "credit growth",
        "NPA", "interest rate", "monetary policy", "MPC", "liquidity",
        "CRR", "SLR", "HDFC", "ICICI", "SBI", "Axis", "Kotak",
        "financial services", "fintech", "insurance",
    ],
    "Government Securities": [
        "repo rate", "gilt", "bond yield", "G-sec", "government bond",
        "monetary policy", "RBI", "10-year", "treasury", "SDL",
        "state development loan", "yield curve",
    ],
    "Information Technology": [
        "IT sector", "Infosys", "TCS", "Wipro", "HCL", "Tech Mahindra",
        "software", "US tariff", "client spending", "tech spending",
        "Nifty IT", "IT index", "outsourcing", "digital",
    ],
    "Infrastructure": [
        "capex", "infrastructure", "budget allocation", "roads", "highways",
        "power sector", "construction", "L&T", "NHAI", "smart cities",
        "capital expenditure", "gati shakti",
    ],
    "Healthcare": [
        "FDA", "pharma", "pharmaceutical", "ANDA", "drug approval",
        "hospital", "Sun Pharma", "Dr Reddy", "Cipla", "Lupin",
        "healthcare", "medical", "USFDA", "generic",
    ],
    "Energy": [
        "crude", "oil", "OPEC", "Brent", "petroleum", "fuel",
        "energy", "refinery", "ONGC", "IOC", "BPCL", "natural gas",
    ],
    "Gold": [
        "gold", "precious metal", "safe haven", "central bank buying",
        "bullion", "MCX gold", "sovereign gold bond",
    ],
    "Automobiles": [
        "auto", "automobile", "EV", "electric vehicle", "vehicle sales",
        "Maruti", "Tata Motors", "Mahindra", "fuel cost", "auto sector",
    ],
    "FMCG": [
        "FMCG", "consumer goods", "HUL", "ITC", "Nestle", "rural demand",
        "consumption", "food inflation", "staples",
    ],
    "Metals": [
        "steel", "metal", "iron ore", "aluminium", "copper", "zinc",
        "Tata Steel", "JSW", "Hindalco", "SAIL", "China demand",
    ],
    "Real Estate": [
        "real estate", "property", "housing", "realty", "DLF",
        "home loan", "mortgage", "residential",
    ],
    "Capital Goods": [
        "capital goods", "defence", "manufacturing", "order book",
        "Siemens", "ABB", "Bharat Electronics", "HAL", "BHEL",
    ],
}

SECOND_ORDER_MAP = {
    "Energy": ["Infrastructure", "Automobiles", "FMCG", "Metals"],
    "Financial Services": ["Real Estate", "Automobiles", "Infrastructure", "Capital Goods"],
    "Government Securities": ["Financial Services", "Real Estate"],
    "Information Technology": ["Financial Services", "Consumer Discretionary"],
    "Infrastructure": ["Metals", "Capital Goods", "Energy"],
    "Gold": ["Government Securities"],
    "Automobiles": ["Energy", "Metals"],
    "Healthcare": ["FMCG"],
    "FMCG": ["Automobiles"],
}

DIRECTION_KEYWORDS = {
    "bullish": [
        "cut", "surge", "rally", "approval", "boost", "record high",
        "upgrade", "beat", "outperform", "growth", "rise", "gain",
        "positive", "strong", "bullish", "up", "high", "increase",
    ],
    "bearish": [
        "hike", "fall", "selloff", "miss", "delay", "freeze", "crash",
        "decline", "drop", "loss", "weak", "bearish", "down", "low",
        "cut guidance", "warning", "risk", "pressure", "concern",
    ],
}

SEVERITY_KEYWORDS = {
    "high": [
        "crash", "surge", "record", "historic", "unprecedented",
        "crisis", "emergency", "major", "significant", "sharp",
        "massive", "dramatic", "2%", "3%", "4%", "5%",
    ],
    "low": [
        "marginal", "slight", "minor", "small", "modest", "gradual",
        "0.1%", "0.2%", "0.25%", "steady", "stable", "unchanged",
    ],
}


def _keyword_extract(event_text: str) -> dict:
    """Deterministic keyword-based sector extraction. Returns result with confidence score."""
    text_lower = event_text.lower()

    direct_sectors: list[str] = []
    sector_scores: dict[str, float] = {}

    for sector, keywords in SECTOR_KEYWORD_MAP.items():
        matches = sum(1 for kw in keywords if kw.lower() in text_lower)
        if matches >= 2:
            score = min(matches / 3, 1.0)
            sector_scores[sector] = score
            direct_sectors.append(sector)

    second_order: list[str] = []
    for sector in direct_sectors:
        if sector_scores.get(sector, 0) >= 0.5:
            for so_sector in SECOND_ORDER_MAP.get(sector, []):
                if so_sector not in direct_sectors and so_sector not in second_order:
                    second_order.append(so_sector)

    bullish_count = sum(1 for kw in DIRECTION_KEYWORDS["bullish"] if kw.lower() in text_lower)
    bearish_count = sum(1 for kw in DIRECTION_KEYWORDS["bearish"] if kw.lower() in text_lower)

    if bullish_count > bearish_count:
        direction = "bullish"
    elif bearish_count > bullish_count:
        direction = "bearish"
    else:
        direction = "mixed"

    high_count = sum(1 for kw in SEVERITY_KEYWORDS["high"] if kw.lower() in text_lower)
    low_count = sum(1 for kw in SEVERITY_KEYWORDS["low"] if kw.lower() in text_lower)

    if high_count > 0:
        severity = "high"
    elif low_count > 0:
        severity = "low"
    else:
        severity = "medium"

    if not direct_sectors:
        confidence = 0.0
    else:
        avg_sector_score = sum(sector_scores.values()) / len(sector_scores)
        direction_confidence = abs(bullish_count - bearish_count) / max(
            bullish_count + bearish_count, 1
        )
        confidence = min(avg_sector_score * 0.7 + direction_confidence * 0.3, 1.0)

    return {
        "direct_sectors": direct_sectors[:5],
        "second_order_sectors": second_order[:4],
        "direction": direction,
        "severity": severity,
        "confidence": round(confidence, 2),
        "method": "keyword",
    }


# ---------------------------------------------------------------------------
# Market signal constants
# ---------------------------------------------------------------------------

YFINANCE_INDICES = {
    "Nifty 50": "^NSEI",
    "Sensex": "^BSESN",
    "Nifty Bank": "^NSEBANK",
    "Nifty IT": "^CNXIT",
    "Nifty Pharma": "^CNXPHARMA",
    "Gold": "GC=F",
    "Crude Oil": "CL=F",
    "USD/INR": "USDINR=X",
}

PRICE_MOVE_THRESHOLD = 1.5

RBI_MPC_DATES = [
    {
        "date": "2026-08-05", "end_date": "2026-08-07",
        "label": "RBI MPC Meeting — Rate Decision",
        "description": "Bi-monthly monetary policy review. Current repo rate 5.25%, neutral stance. Markets watching for rate cut signals.",
        "impact": "high",
        "sectors": ["Financial Services", "Government Securities", "Real Estate"],
    },
    {
        "date": "2026-10-07", "end_date": "2026-10-09",
        "label": "RBI MPC Meeting — Rate Decision",
        "description": "Third bi-monthly review of FY2026-27.",
        "impact": "high",
        "sectors": ["Financial Services", "Government Securities", "Real Estate"],
    },
    {
        "date": "2026-12-02", "end_date": "2026-12-04",
        "label": "RBI MPC Meeting — Rate Decision",
        "description": "Fourth bi-monthly review of FY2026-27.",
        "impact": "high",
        "sectors": ["Financial Services", "Government Securities", "Real Estate"],
    },
    {
        "date": "2027-02-03", "end_date": "2027-02-05",
        "label": "RBI MPC Meeting — Rate Decision",
        "description": "Final bi-monthly review of FY2026-27.",
        "impact": "high",
        "sectors": ["Financial Services", "Government Securities", "Real Estate"],
    },
]

FED_DATES = [
    {
        "date": "2026-07-28", "end_date": "2026-07-29",
        "label": "US Fed FOMC Meeting — Rate Decision",
        "description": "Fed holds rate at 3.5-3.75%. New chair Kevin Warsh presiding. Markets pricing no cut in 2026.",
        "impact": "high",
        "sectors": ["Financial Services", "Information Technology", "Gold"],
    },
    {
        "date": "2026-09-15", "end_date": "2026-09-16",
        "label": "US Fed FOMC Meeting — Rate Decision + SEP",
        "description": "Includes Summary of Economic Projections and dot plot update.",
        "impact": "high",
        "sectors": ["Financial Services", "Information Technology", "Gold"],
    },
    {
        "date": "2026-10-27", "end_date": "2026-10-28",
        "label": "US Fed FOMC Meeting — Rate Decision",
        "description": "Sixth FOMC meeting of 2026.",
        "impact": "high",
        "sectors": ["Financial Services", "Information Technology", "Gold"],
    },
    {
        "date": "2026-12-08", "end_date": "2026-12-09",
        "label": "US Fed FOMC Meeting — Rate Decision + SEP",
        "description": "Final FOMC meeting of 2026. Includes dot plot.",
        "impact": "high",
        "sectors": ["Financial Services", "Information Technology", "Gold"],
    },
]

EARNINGS_SEASONS = [
    {
        "date": "2026-07-01", "end_date": "2026-08-15",
        "label": "Q1 FY27 Earnings Season",
        "description": "Results for April-June 2026. IT, BFSI and FMCG results closely watched.",
        "impact": "medium",
        "sectors": ["Information Technology", "Financial Services", "FMCG", "Healthcare"],
    },
    {
        "date": "2026-10-01", "end_date": "2026-11-15",
        "label": "Q2 FY27 Earnings Season",
        "description": "Results for July-September 2026.",
        "impact": "medium",
        "sectors": ["Information Technology", "Financial Services", "FMCG", "Healthcare"],
    },
]

ECONOMIC_DATA = [
    {
        "date": "2026-07-14",
        "label": "India CPI Inflation Data — June 2026",
        "description": "Monthly retail inflation release. RBI target: 4%. Crude oil and food prices key watch.",
        "impact": "medium",
        "sectors": ["Government Securities", "Financial Services", "FMCG"],
    },
    {
        "date": "2026-07-31",
        "label": "India GDP Q4 FY26 Final Estimate",
        "description": "Full year FY26 GDP growth estimate. RBI projects 6.9%.",
        "impact": "high",
        "sectors": ["Financial Services", "Infrastructure", "Capital Goods"],
    },
    {
        "date": "2026-08-12",
        "label": "India CPI Inflation Data — July 2026",
        "description": "Monthly retail inflation release.",
        "impact": "medium",
        "sectors": ["Government Securities", "Financial Services"],
    },
    {
        "date": "2026-09-12",
        "label": "India CPI Inflation Data — August 2026",
        "description": "Monthly retail inflation release. Pre-RBI MPC watch.",
        "impact": "medium",
        "sectors": ["Government Securities", "Financial Services"],
    },
    {
        "date": "2026-07-31",
        "label": "NSE F&O Monthly Expiry — July 2026",
        "description": "Monthly derivatives expiry. Expect volatility in index and stock futures.",
        "impact": "medium",
        "sectors": ["Financial Services"],
    },
    {
        "date": "2026-08-27",
        "label": "NSE F&O Monthly Expiry — August 2026",
        "description": "Monthly derivatives expiry.",
        "impact": "medium",
        "sectors": ["Financial Services"],
    },
    {
        "date": "2026-09-24",
        "label": "NSE F&O Monthly Expiry — September 2026",
        "description": "Monthly derivatives expiry. Coincides with pre-Fed meeting period.",
        "impact": "medium",
        "sectors": ["Financial Services"],
    },
]


# ---------------------------------------------------------------------------
# Market signal helper functions
# ---------------------------------------------------------------------------

def _get_next_nse_expiry() -> list[dict]:
    today = date.today()
    upcoming = []
    for months_ahead in range(3):
        d = today + relativedelta(months=months_ahead)
        last_day = date(d.year, d.month, 1) + relativedelta(months=1) - timedelta(days=1)
        offset = (last_day.weekday() - 3) % 7
        last_thursday = last_day - timedelta(days=offset)
        if last_thursday >= today:
            upcoming.append({
                "date": last_thursday.isoformat(),
                "label": f"NSE Monthly F&O Expiry — {last_thursday.strftime('%B %Y')}",
                "impact": "medium",
                "sectors": ["Financial Services"],
            })
    return upcoming


def _get_upcoming_events(days_ahead: int = 60) -> list[dict]:
    today = date.today()
    cutoff = today + timedelta(days=days_ahead)
    all_events = RBI_MPC_DATES + FED_DATES + EARNINGS_SEASONS + ECONOMIC_DATA
    events = []
    for event in all_events:
        event_date = date.fromisoformat(event["date"])
        if today <= event_date <= cutoff:
            days_away = (event_date - today).days
            events.append({
                **event,
                "days_away": days_away,
                "is_this_week": days_away <= 7,
                "is_this_month": days_away <= 30,
            })
    return sorted(events, key=lambda x: x["date"])


def _fetch_price_signals() -> list[dict]:
    signals = []
    print(f"DEBUG price signals: starting fetch for {len(YFINANCE_INDICES)} indices")
    for name, ticker in YFINANCE_INDICES.items():
        try:
            data = yf.download(ticker, period="5d", progress=False, auto_adjust=True)
            if len(data) >= 2:
                prev_close = float(data["Close"].iloc[-2])
                curr_close = float(data["Close"].iloc[-1])
                pct_change = ((curr_close - prev_close) / prev_close) * 100
                last_date = str(data.index[-1].date())
                is_alert = abs(pct_change) >= PRICE_MOVE_THRESHOLD
                direction = "up" if pct_change > 0 else "down"
                signals.append({
                    "title": f"{name}: {curr_close:,.0f}",
                    "index": name,
                    "current_value": round(curr_close, 2),
                    "change_pct": round(pct_change, 2),
                    "direction": direction,
                    "is_alert": is_alert,
                    "last_date": last_date,
                    "severity": "high" if abs(pct_change) >= 3 else "medium" if is_alert else "normal",
                })
        except Exception as e:
            print(f"yfinance ERROR for {name}: {type(e).__name__}: {e}")
            continue
    print(f"DEBUG price signals: returning {len(signals)} signals")
    return signals





# --- Module-level singletons ---
data_loader = DataLoader()
graph_builder = GraphBuilder(data_loader)
vector_store = VectorStore()

_anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

mcp = FastMCP("pravar-ai-tools")


def _extract_json_text(raw: str) -> str:
    """Strip markdown code fences (```json ... ```) that models sometimes add."""
    raw = raw.strip()
    if raw.startswith("```"):
        newline = raw.find("\n")
        raw = raw[newline + 1:] if newline != -1 else raw[3:]
        last_fence = raw.rfind("```")
        if last_fence != -1:
            raw = raw[:last_fence]
    return raw.strip()

# ---------------------------------------------------------------------------
# TOOL 1: fetch_market_signals
# ---------------------------------------------------------------------------

@mcp.tool()
async def fetch_market_signals() -> dict:
    """
    Fetch combined national and global financial market news.
    Applies two-stage filtering: hard keyword exclude then Haiku AI classification.
    Returns unified news feed with national/global tags sorted by recency.
    """
    price_signals = _fetch_price_signals()
    upcoming_events = _get_upcoming_events(days_ahead=90)

    articles = _fetch_combined_news()
    articles = sorted(articles, key=lambda x: x.get("published_at", ""), reverse=True)

    return {
        "price_signals": price_signals,
        "combined_news": articles,
        "india_news": [],
        "global_news": [],
        "policy_news": [],
        "upcoming_events": upcoming_events,
        "fetched_at": datetime.utcnow().isoformat() + "Z",
    }


# ---------------------------------------------------------------------------
# TOOL 2: extract_event_sectors  (hybrid: keyword-first, Haiku fallback)
# ---------------------------------------------------------------------------

_CONFIDENCE_THRESHOLD = 0.8


@traceable(name="extract_event_sectors")
def _extract_event_sectors_sync(event_text: str) -> dict:
    """Keyword-first hybrid extraction. Falls back to Claude Haiku when confidence is low."""
    # Stage 1 — deterministic, instant, zero LLM cost
    keyword_result = _keyword_extract(event_text)

    if keyword_result["confidence"] >= _CONFIDENCE_THRESHOLD and keyword_result["direct_sectors"]:
        keyword_result["reasoning"] = (
            f"High confidence keyword match ({keyword_result['confidence']:.0%}). "
            "Sectors identified deterministically — no LLM call needed."
        )
        return keyword_result

    # Stage 2 — low confidence: fall back to Claude Haiku
    logger.info(
        "Keyword confidence %.0f%% below threshold — using Claude Haiku for sector extraction.",
        keyword_result["confidence"] * 100,
    )

    keyword_hint = ""
    if keyword_result["direct_sectors"]:
        keyword_hint = (
            f"\nKeyword analysis suggests these sectors may be relevant: "
            f"{keyword_result['direct_sectors']}. "
            "Confirm or correct based on full context."
        )

    system_msg = (
        "You are a financial analyst specialising in Indian equity and debt markets. "
        "Analyse market events and identify sector impacts. "
        "Always respond in valid JSON only. No preamble. No markdown."
    )
    user_msg = (
        f"Analyse this Indian market event and return sector impacts as JSON.\n\n"
        f"Event: {event_text}"
        f"{keyword_hint}\n\n"
        f"Known sectors (use only these): {KNOWN_SECTORS}\n\n"
        "Return exactly this JSON:\n"
        "{\n"
        '  "direct_sectors": ["sector1", "sector2"],\n'
        '  "second_order_sectors": ["sector3"],\n'
        '  "direction": "bullish" or "bearish" or "mixed",\n'
        '  "severity": "low" or "medium" or "high",\n'
        '  "confidence": 0.95,\n'
        '  "method": "llm",\n'
        '  "reasoning": "brief explanation"\n'
        "}\n\n"
        "Rules:\n"
        "- Only use sectors from the known sectors list\n"
        "- Direct = immediately and primarily affected\n"
        "- Second order = affected through supply chain, cost, or sentiment\n"
        "- Severity: low=routine news, medium=notable move, high=major structural event\n"
        "- Confidence: your confidence in the sector identification (0.0 to 1.0)"
    )

    for attempt in range(2):
        try:
            response = _anthropic_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                system=system_msg,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = response.content[0].text
            result = json.loads(_extract_json_text(raw))
            result["method"] = "llm"

            known_set = set(KNOWN_SECTORS)
            result["direct_sectors"] = [
                s for s in result.get("direct_sectors", []) if s in known_set
            ]
            result["second_order_sectors"] = [
                s for s in result.get("second_order_sectors", []) if s in known_set
            ]
            return result
        except Exception as exc:
            logger.warning(
                "extract_event_sectors LLM attempt %d failed: %s", attempt + 1, exc
            )
            if attempt == 1:
                logger.warning("LLM fallback failed — returning keyword result.")
                keyword_result["reasoning"] = "LLM fallback failed. Using keyword result."
                return keyword_result
    return {}


@mcp.tool()
async def extract_event_sectors(event_text: str) -> dict:
    """
    Analyse a market event and extract directly and second-order affected sectors.
    Uses keyword matching for standard events (instant, free) and falls back to
    Claude Haiku for novel or ambiguous events. Returns sectors, direction,
    severity, confidence score and method used.
    """
    return _extract_event_sectors_sync(event_text)


# ---------------------------------------------------------------------------
# TOOL 3: traverse_portfolio_graph
# ---------------------------------------------------------------------------

@mcp.tool()
async def traverse_portfolio_graph(
    sectors: list[str],
    direct_sectors: list[str] = None,
    second_order_sectors: list[str] = None,
) -> list[dict]:
    """
    Given affected sectors, traverse portfolio graph to find investors with
    material exposure. Returns investors sorted by exposure % descending,
    filtered to those above the exposure threshold. Tags each affected holding
    as direct or second_order impact for RM clarity.
    """
    return graph_builder.get_full_impact(
        sectors,
        direct_sectors=direct_sectors,
        second_order_sectors=second_order_sectors,
    )


# ---------------------------------------------------------------------------
# TOOL 4: get_cio_outlook
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_cio_outlook(sectors: list[str]) -> list[str]:
    """
    Retrieve CIO house view for given sectors from pre-ingested CIO outlook.
    Use this to ground recommendations in the firm's investment thesis.
    Always call before generate_rm_card.
    """
    return vector_store.query_cio_outlook(sectors)


# ---------------------------------------------------------------------------
# TOOL 5: get_portfolio
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_portfolio(investor_id: str) -> dict:
    """
    Get complete portfolio for a specific investor including all holdings,
    weights, values and profile. Use in copilot when RM asks about a specific investor.
    """
    return data_loader.get_investor(investor_id)


# ---------------------------------------------------------------------------
# TOOL 6: get_product_universe
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_product_universe(risk_profile: str, sectors: list[str]) -> list[dict]:
    """
    Get eligible products from approved product universe filtered by investor
    risk profile and relevant sectors. CRITICAL: This is the ONLY source of
    recommendations. Never recommend any fund not returned by this tool.
    Always call before generate_rm_card.
    """
    products = data_loader.filter_products(risk_profile, sectors)
    # Hard verification: every returned fund_id must exist in fund_map
    verified = [p for p in products if p["fund_id"] in data_loader.fund_map]
    return verified


# ---------------------------------------------------------------------------
# TOOL 7: generate_rm_card
# ---------------------------------------------------------------------------

@traceable(name="generate_rm_card")
def _generate_rm_card_sync(
    investor: dict,
    event_text: str,
    affected_holdings: list[dict],
    eligible_products: list[dict],
    cio_views: list[str],
    exposure_pct: float,
) -> dict:
    from agent.prompts import RM_CARD_GENERATION_PROMPT

    system_prompt = RM_CARD_GENERATION_PROMPT.format(
        MAX_RECOMMENDATIONS=config.MAX_RECOMMENDATIONS,
        MAX_RM_MESSAGE_WORDS=config.MAX_RM_MESSAGE_WORDS,
    )
    user_msg = (
        f"Investor profile: {json.dumps(investor, indent=2)}\n\n"
        f"Market event: {event_text}\n\n"
        f"CIO house views:\n{chr(10).join(cio_views)}\n\n"
        f"Eligible products — ONLY recommend from this list (top 5 by relevance):\n"
        f"{json.dumps(eligible_products[:5], indent=2)}\n\n"
        f"Investor exposure to event sectors: {exposure_pct:.1f}%\n\n"
        "Output valid JSON with EXACTLY these fields — no others, no markdown:\n"
        "{\n"
        '  "investor_id": "...",\n'
        '  "investor_name": "...",\n'
        '  "event_summary": "one sentence max 15 words",\n'
        '  "recommendations": [\n'
        '    {"fund_id": "MF0XX", "fund_name": "...", '
        '"action": "BUY|TOP_UP|HOLD|SWITCH|WATCH", '
        '"rationale": "one sentence max 20 words"}\n'
        '  ],\n'
        '  "rm_message": "2 sentences max 40 words total",\n'
        '  "generated_at": "ISO timestamp"\n'
        "}"
    )

    response = _anthropic_client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=800,
        system=system_prompt,
        messages=[{"role": "user", "content": user_msg}],
    )
    raw = response.content[0].text
    card = json.loads(_extract_json_text(raw))

    # POST-GENERATION GUARDRAIL: every fund_id must exist in fund_map
    for rec in card.get("recommendations", []):
        if rec.get("fund_id") not in data_loader.fund_map:
            raise ValueError(
                f"generate_rm_card returned unknown fund_id '{rec.get('fund_id')}'. "
                "This fund is not in the approved product catalogue."
            )

    return card


@mcp.tool()
async def generate_rm_card(
    investor_id: str,
    event_text: str,
    affected_holdings: list[dict],
    eligible_products: list[dict],
    cio_views: list[str],
    exposure_pct: float,
) -> dict:
    """
    Generate RM recommendation card for one investor for a market event.
    Strictly constrained to eligible_products provided. Designed for RM to
    read in under 30 seconds.
    """
    investor = data_loader.get_investor(investor_id)
    return _generate_rm_card_sync(
        investor=investor,
        event_text=event_text,
        affected_holdings=affected_holdings,
        eligible_products=eligible_products,
        cio_views=cio_views,
        exposure_pct=exposure_pct,
    )
