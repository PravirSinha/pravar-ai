import json
import logging
from datetime import datetime

import anthropic
from langsmith import traceable

import config
from agent.guardrails import guardrail_input
from agent.prompts import COPILOT_SYSTEM_PROMPT
from mcp_server.tools import (
    data_loader,
    extract_event_sectors,
    get_cio_outlook,
    get_portfolio,
    get_product_universe,
    traverse_portfolio_graph,
)

logger = logging.getLogger(__name__)

_anthropic_client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)


# ---------------------------------------------------------------------------
# process_market_event — pure impact analysis, 1 Claude call total
# ---------------------------------------------------------------------------

@traceable(name="process_market_event")
async def process_market_event(event_text: str) -> list[dict]:
    context = {
        "event_text": event_text,
        "sectors": {},
        "affected_investors": [],
        "errors": [],
        "metadata": {"start_time": datetime.utcnow().isoformat()},
    }

    input_check = guardrail_input(event_text)
    if not input_check["valid"]:
        raise ValueError(f"Input guardrail failed: {input_check['reason']}")

    sectors_result = await extract_event_sectors(event_text)
    context["sectors"] = sectors_result
    direct_sectors = sectors_result.get("direct_sectors", [])
    second_order_sectors = sectors_result.get("second_order_sectors", [])
    all_sectors = direct_sectors + second_order_sectors

    affected = await traverse_portfolio_graph(
        all_sectors,
        direct_sectors=direct_sectors,
        second_order_sectors=second_order_sectors,
    )

    cio_views = await get_cio_outlook(all_sectors)

    results = []
    for investor_impact in affected:
        holdings = investor_impact["affected_holdings"]
        results.append({
            "investor_id": investor_impact["investor_id"],
            "investor_name": investor_impact["name"],
            "risk_profile": investor_impact["risk_profile"],
            "age": investor_impact.get("age"),
            "life_stage": investor_impact.get("life_stage"),
            "portfolio_value_inr": investor_impact.get("portfolio_value_inr"),
            "exposure_pct": investor_impact["exposure_pct"],
            "affected_holdings": holdings,
            "direct_exposure_pct": sum(
                h.get("weighted_exposure_pct", h.get("weight_pct", 0))
                for h in holdings
                if h.get("impact_type") == "direct"
            ),
            "second_order_exposure_pct": sum(
                h.get("weighted_exposure_pct", h.get("weight_pct", 0))
                for h in holdings
                if h.get("impact_type") == "second_order"
            ),
            "event_direction": sectors_result.get("direction", "mixed"),
            "event_severity": sectors_result.get("severity", "medium"),
            "cio_views": cio_views,
        })

    context["metadata"]["end_time"] = datetime.utcnow().isoformat()
    return {"investor_impacts": results, "sectors": sectors_result}


# ---------------------------------------------------------------------------
# copilot_chat
# ---------------------------------------------------------------------------

_COPILOT_TOOLS = [
    {
        "name": "get_portfolio",
        "description": "Get complete portfolio for a specific investor including all holdings, weights, values and profile.",
        "input_schema": {
            "type": "object",
            "properties": {
                "investor_id": {"type": "string", "description": "Investor ID e.g. INV001"}
            },
            "required": ["investor_id"],
        },
    },
    {
        "name": "get_product_universe",
        "description": "Get eligible products filtered by investor risk profile and sectors.",
        "input_schema": {
            "type": "object",
            "properties": {
                "risk_profile": {
                    "type": "string",
                    "description": "Conservative, Moderate, or Aggressive",
                },
                "sectors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of sectors",
                },
            },
            "required": ["risk_profile", "sectors"],
        },
    },
    {
        "name": "traverse_portfolio_graph",
        "description": "Find investors with material exposure to given sectors, sorted by exposure % descending.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sectors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of sectors to analyse",
                }
            },
            "required": ["sectors"],
        },
    },
    {
        "name": "get_cio_outlook",
        "description": "Retrieve CIO house view snippets for given sectors.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sectors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of sectors",
                }
            },
            "required": ["sectors"],
        },
    },
]

_TOOL_DISPATCH = {
    "get_portfolio": get_portfolio,
    "get_product_universe": get_product_universe,
    "traverse_portfolio_graph": traverse_portfolio_graph,
    "get_cio_outlook": get_cio_outlook,
}


@traceable(name="copilot_chat")
async def copilot_chat(messages: list[dict], investor_id: str = None) -> str:
    if not messages:
        messages = [{"role": "user", "content": "Hello, I need help analysing portfolio impact."}]

    messages = [m for m in messages if m.get("content", "").strip()]

    if not messages:
        return "Please ask a question about the portfolios or market events."

    # Ensure first message is user role
    if messages and messages[0]["role"] != "user":
        messages = [m for m in messages if m["role"] == "user"][:1] + \
                   [m for m in messages if m["role"] != "user" or
                    messages.index(m) > 0]

    # If still no user message at start, prepend one
    if not messages or messages[0]["role"] != "user":
        messages = [{"role": "user",
                     "content": "Please help me analyse this portfolio."}] + messages

    system_content = COPILOT_SYSTEM_PROMPT

    if investor_id:
        try:
            investor = data_loader.get_investor(investor_id)

            # Derive investor's sectors from current holdings
            investor_sectors = list({
                s
                for h in investor.get("holdings", [])
                for s in h.get("primary_sectors", [])
            })

            # Data lookups — no LLM calls
            eligible_products = data_loader.filter_products(
                investor["risk_profile"], investor_sectors
            )
            from api.dependencies import get_vector_store
            cio_views = get_vector_store().query_cio_outlook(investor_sectors)

            system_content += (
                "\n\n## Active Investor Context\n"
                + json.dumps(investor, indent=2)
                + "\n\n## Eligible Products for this Investor\n"
                + json.dumps(eligible_products[:10], indent=2)
                + "\n\n## CIO House Views for Investor's Sectors\n"
                + "\n".join(cio_views)
                + "\n\nThe RM has opened this investor's context directly from "
                "the dashboard after seeing their exposure to a market event. "
                "Answer their question directly using the data provided above. "
                "When recommending products, only use funds from the "
                "eligible_products list provided."
            )
        except KeyError:
            pass

    # Anthropic: system is a top-level param; messages must not contain a system role
    chat_messages = list(messages)

    print(f"DEBUG copilot: {len(chat_messages)} messages, investor={investor_id}")
    print(f"DEBUG first message: {chat_messages[0] if chat_messages else 'EMPTY'}")

    response = _anthropic_client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=config.COPILOT_MAX_TOKENS,
        system=system_content,
        messages=chat_messages,
    )

    reply = ""
    for block in response.content:
        if hasattr(block, "text"):
            reply += block.text

    if not reply:
        reply = "I could not generate a response. Please try again."

    return reply
