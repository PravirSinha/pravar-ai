import logging
from datetime import datetime

from config import (
    MAX_RM_MESSAGE_WORDS,
    MAX_RECOMMENDATIONS,
    RISK_ORDER,
    RISK_PROFILE_CEILING,
)

logger = logging.getLogger(__name__)

_FINANCIAL_KEYWORDS = {
    "rate", "market", "sector", "index", "rbi", "sebi", "nse", "bse",
    "nifty", "sensex", "fund", "equity", "debt", "inflation", "gdp",
    "earnings", "rupee", "bond", "yield", "bank", "stock", "share",
    "portfolio", "fii", "dii", "opec", "crude", "gold", "pharma",
    "it", "infra",
    # Extended — broader financial/business vocabulary
    "shares", "invest", "profit", "loss", "trade", "economy", "economic",
    "finance", "financial", "business", "growth", "decline", "surge",
    "fall", "rally", "crash", "oil", "commodity", "commodities",
    "export", "import", "revenue",
}

_CONSERVATIVE_BLOCKED_SUB_CATEGORIES = {
    "Small Cap",
    "Sectoral - Technology",
    "Sectoral - Healthcare",
    "Sectoral - Banking & Financial Services",
    "Sectoral - Infrastructure",
}


def guardrail_input(event_text: str) -> dict:
    text = event_text.strip()

    if not text:
        return {"valid": False, "reason": "Event text is empty."}

    if len(text) < 20:
        return {
            "valid": False,
            "reason": f"Event text too short ({len(text)} chars). Minimum 20 characters required.",
        }

    words_lower = set(text.lower().split())
    if not words_lower.intersection(_FINANCIAL_KEYWORDS):
        logger.warning(
            "guardrail_input: no recognised financial keywords in event text — "
            "passing through for LLM relevance judgement. Text: %.80s", text
        )

    return {"valid": True, "reason": "OK"}


def guardrail_mid_pipeline(
    recommendations: list[dict], investor: dict, fund_map: dict
) -> dict:
    violations = []
    investor_risk = investor.get("risk_profile", "Moderate")
    ceiling = RISK_PROFILE_CEILING.get(investor_risk, "Very High")
    max_allowed_score = RISK_ORDER.get(ceiling, 5)

    # Build holding weight lookup for redundancy check
    holding_weights: dict[str, float] = {
        h["fund_id"]: h["weight_pct"] for h in investor.get("holdings", [])
    }

    for rec in recommendations:
        fund_id = rec.get("fund_id", "")

        # 1. Fund must exist in approved universe
        if fund_id not in fund_map:
            violations.append(
                f"CRITICAL: fund_id '{fund_id}' not found in approved product catalogue."
            )
            continue

        fund = fund_map[fund_id]
        fund_risk = fund.get("risk_grade", "Very High")
        fund_score = RISK_ORDER.get(fund_risk, 5)

        # 2. Risk ceiling check
        if fund_score > max_allowed_score:
            violations.append(
                f"RISK VIOLATION: '{fund_id}' ({fund['fund_name']}) has risk grade "
                f"'{fund_risk}' which exceeds ceiling '{ceiling}' for {investor_risk} investor."
            )

        # 3. Conservative investor blocked sub-categories
        if investor_risk == "Conservative":
            sub_cat = fund.get("sub_category", "")
            if sub_cat in _CONSERVATIVE_BLOCKED_SUB_CATEGORIES:
                violations.append(
                    f"PROFILE VIOLATION: '{fund_id}' ({fund['fund_name']}) is sub-category "
                    f"'{sub_cat}' which is not permitted for Conservative investors."
                )

        # 4. Redundancy warning (already holds >25% in this fund)
        existing_weight = holding_weights.get(fund_id, 0.0)
        if existing_weight > 25.0:
            violations.append(
                f"REDUNDANCY WARNING: investor already holds {existing_weight:.1f}% in "
                f"'{fund_id}' ({fund['fund_name']}). Consider diversification."
            )

    return {"valid": len(violations) == 0, "violations": violations}


def guardrail_output(rm_card: dict) -> dict:
    required_fields = [
        "investor_id", "investor_name", "event_summary",
        "exposure_pct", "recommendations", "rm_message", "generated_at",
    ]
    issues = []

    for field in required_fields:
        if field not in rm_card or rm_card[field] is None:
            issues.append(f"Missing required field: '{field}'.")

    if "rm_message" in rm_card and rm_card["rm_message"]:
        word_count = len(str(rm_card["rm_message"]).split())
        if word_count > MAX_RM_MESSAGE_WORDS:
            issues.append(
                f"rm_message has {word_count} words; maximum is {MAX_RM_MESSAGE_WORDS}."
            )

    if "recommendations" in rm_card and isinstance(rm_card["recommendations"], list):
        if len(rm_card["recommendations"]) > MAX_RECOMMENDATIONS:
            issues.append(
                f"recommendations has {len(rm_card['recommendations'])} items; "
                f"maximum is {MAX_RECOMMENDATIONS}."
            )

    if "generated_at" in rm_card and rm_card["generated_at"]:
        try:
            datetime.fromisoformat(str(rm_card["generated_at"]).replace("Z", "+00:00"))
        except ValueError:
            issues.append(
                f"generated_at '{rm_card['generated_at']}' is not a valid ISO timestamp."
            )

    return {"valid": len(issues) == 0, "issues": issues}
