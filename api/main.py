import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from agent.orchestrator import copilot_chat, process_market_event
from api.dependencies import get_data_loader, get_graph_builder, get_vector_store
from api.models import (
    CopilotRequest,
    CopilotResponse,
    EvalResult,
    ImpactResponse,
    InvestorSummary,
    RMCard,
)
from config import EVAL_RESULTS_DIR
from mcp_server.tools import data_loader as _mcp_data_loader
from mcp_server.tools import fetch_market_signals

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    dl = get_data_loader()
    get_graph_builder()
    get_vector_store()
    logger.info(
        "Pravar.AI started — %d investors, %d funds loaded.",
        len(dl.investor_map), len(dl.fund_map),
    )
    yield


app = FastAPI(
    title="Pravar.AI API",
    description="Market Signal to Portfolio Recommendation Agent",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/events")
async def get_events():
    result = await fetch_market_signals()
    if isinstance(result, dict):
        return result
    return {"combined_news": [], "upcoming_events": [], "price_signals": []}


@app.post("/impact", response_model=ImpactResponse)
async def analyse_impact(body: dict):
    event_text = body.get("event_text", "")
    if not event_text:
        raise HTTPException(status_code=400, detail="event_text is required.")

    try:
        output = await process_market_event(event_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("/impact failed: %s", exc)
        raise HTTPException(status_code=500, detail="Impact analysis failed.")

    results = output.get("investor_impacts", [])
    sectors_data = output.get("sectors", {})

    rm_cards_out: list[RMCard] = []
    for r in results:
        rm_cards_out.append(
            RMCard(
                investor_id=r.get("investor_id", ""),
                investor_name=r.get("investor_name", ""),
                risk_profile=r.get("risk_profile"),
                exposure_pct=float(r.get("exposure_pct", 0.0)),
                affected_holdings=[
                    {
                        **h,
                        "weight_pct": h.get("weight_pct") or h.get("weighted_exposure_pct", 0.0),
                    }
                    for h in r.get("affected_holdings", [])
                ],
                age=r.get("age"),
                life_stage=r.get("life_stage"),
                portfolio_value_inr=r.get("portfolio_value_inr"),
                event_direction=r.get("event_direction"),
                event_severity=r.get("event_severity"),
                cio_views=r.get("cio_views"),
            )
        )

    return ImpactResponse(
        event_text=event_text,
        affected_investor_count=len(rm_cards_out),
        rm_cards=rm_cards_out,
        sectors=sectors_data,
    )


@app.get("/portfolios", response_model=list[InvestorSummary])
async def list_portfolios():
    dl = get_data_loader()
    return [
        InvestorSummary(
            investor_id=inv["investor_id"],
            name=inv["name"],
            risk_profile=inv["risk_profile"],
            age=inv["age"],
            life_stage=inv["life_stage"],
            portfolio_value_inr=inv["portfolio_value_inr"],
            holding_count=len(inv["holdings"]),
        )
        for inv in dl.get_all_investors()
    ]


@app.get("/portfolios/{investor_id}")
async def get_investor(investor_id: str):
    dl = get_data_loader()
    try:
        return dl.get_investor(investor_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Investor '{investor_id}' not found.")


@app.post("/copilot", response_model=CopilotResponse)
async def copilot(request: CopilotRequest):
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    reply = await copilot_chat(messages=messages, investor_id=request.investor_id)
    return CopilotResponse(response=reply)


@app.get("/evals/latest", response_model=EvalResult)
async def get_latest_eval():
    results_path = EVAL_RESULTS_DIR / "latest_run.json"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="No eval runs yet.")
    data = json.loads(results_path.read_text(encoding="utf-8"))
    return EvalResult(**data)


@app.get("/preloaded-events")
async def get_preloaded_events():
    return [
        {
            "id": "pre_001",
            "title": "RBI cuts repo rate by 25bps to 6.0%",
            "description": "MPC voted 4-2, CPI at 3.8%, bond yields fell 12bps",
            "source": "Economic Times",
            "published_at": "2025-06-06T10:30:00Z",
            "severity": "high",
            "direction": "bullish",
            "affected_sectors": ["Financial Services", "Government Securities"],
            "event_text": (
                "RBI cuts repo rate by 25bps to 6.0%, third consecutive cut in 2025. "
                "MPC voted 4-2, CPI at 3.8%, bond yields fell 12bps."
            ),
            "rm_cards": [],
        },
        {
            "id": "pre_002",
            "title": "Nifty IT falls 2.8% on US tariff fears",
            "description": "TCS down 3.1%, Infosys down 2.9%, client spending freeze",
            "source": "Mint",
            "published_at": "2025-04-10T09:15:00Z",
            "severity": "medium",
            "direction": "bearish",
            "affected_sectors": ["Information Technology"],
            "event_text": (
                "Nifty IT falls 2.8% as US tariff fears trigger client spending freeze. "
                "TCS down 3.1%, Infosys down 2.9%."
            ),
            "rm_cards": [],
        },
    ]


@app.get("/book-overview")
async def get_book_overview():
    dl = get_data_loader()
    all_inv = list(dl.investor_map.values())
    risk_split: dict[str, int] = {}
    for inv in all_inv:
        rp = inv.get("risk_profile", "Unknown")
        risk_split[rp] = risk_split.get(rp, 0) + 1
    return {
        "total_aum": sum(inv["portfolio_value_inr"] for inv in all_inv),
        "total_investors": len(all_inv),
        "risk_split": risk_split,
        "products_available": len(dl.fund_map),
    }


@app.post("/evals/run")
async def trigger_eval(background_tasks: BackgroundTasks):
    from evals.eval_runner import run_golden_eval
    background_tasks.add_task(run_golden_eval)
    return {"status": "running", "message": "Eval suite started. Check /evals/latest in 2-3 minutes."}
