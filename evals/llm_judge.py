import json
import logging

import anthropic
from langsmith import traceable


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

import config
from agent.prompts import LLM_JUDGE_PROMPT
from config import ANTHROPIC_API_KEY, ANTHROPIC_EVAL_MODEL, MIN_JUDGE_SCORE

logger = logging.getLogger(__name__)

_anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


@traceable(name="llm_judge", tags=["eval"])
def _judge_rm_card_sync(rm_card: dict, event: dict, fund_map: dict) -> dict:
    eligible_fund_ids = list(fund_map.keys())
    user_msg = (
        f"Recommendation card to evaluate:\n{json.dumps(rm_card, indent=2)}\n\n"
        f"Market event: {event.get('event_text', '')}\n\n"
        f"Eligible fund IDs for this investor: {eligible_fund_ids}"
    )

    response = _anthropic_client.messages.create(
        model=ANTHROPIC_EVAL_MODEL,
        max_tokens=1024,
        system=LLM_JUDGE_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    raw = response.content[0].text
    result = json.loads(_extract_json_text(raw))

    # Compute avg_score from the 5 dimensions
    dims = ["relevance", "constraint", "personalisation", "actionability", "accuracy"]
    scores = [result.get(d, 0) for d in dims]
    result["avg_score"] = round(sum(scores) / len(scores), 2)

    return result


async def judge_rm_card(rm_card: dict, event: dict, fund_map: dict) -> dict:
    return _judge_rm_card_sync(rm_card, event, fund_map)


async def judge_all_cards(
    rm_cards: list[dict], event: dict, fund_map: dict
) -> dict:
    per_card_scores: list[dict] = []
    constraint_violations = 0

    for card in rm_cards:
        try:
            scores = await judge_rm_card(card, event, fund_map)
            per_card_scores.append(
                {"investor_id": card.get("investor_id"), "scores": scores}
            )
            if scores.get("constraint", 5) < 5:
                constraint_violations += 1
        except Exception as exc:
            logger.error(
                "LLM judge failed for %s: %s", card.get("investor_id"), exc
            )
            per_card_scores.append(
                {"investor_id": card.get("investor_id"), "scores": None, "error": str(exc)}
            )

    valid_scores = [
        s["scores"]["avg_score"]
        for s in per_card_scores
        if s["scores"] and "avg_score" in s["scores"]
    ]
    avg_overall = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else 0.0

    return {
        "per_card_scores": per_card_scores,
        "avg_overall_score": avg_overall,
        "constraint_violations": constraint_violations,
        "meets_threshold": avg_overall >= MIN_JUDGE_SCORE and constraint_violations == 0,
    }
