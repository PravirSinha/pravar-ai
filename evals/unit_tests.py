from datetime import datetime

from config import MAX_RECOMMENDATIONS, MAX_RM_MESSAGE_WORDS, UNIT_TEST_PASS_RATE


def run_all_unit_tests(
    pipeline_results: list[dict], event: dict, fund_map: dict
) -> dict:
    passed = 0
    failed = 0
    failures: list[str] = []

    def assert_check(condition: bool, message: str):
        nonlocal passed, failed
        if condition:
            passed += 1
        else:
            failed += 1
            failures.append(message)

    for card in pipeline_results:
        inv_id = card.get("investor_id", "<unknown>")
        prefix = f"[{inv_id}]"

        # 1. Required fields present
        for field in [
            "investor_id", "investor_name", "event_summary",
            "exposure_pct", "recommendations", "rm_message", "generated_at",
        ]:
            assert_check(
                field in card and card[field] is not None,
                f"{prefix} Missing required field: '{field}'.",
            )

        recommendations = card.get("recommendations", [])

        # 2. Every fund_id in recommendations exists in fund_map (CRITICAL)
        for rec in recommendations:
            fid = rec.get("fund_id", "")
            assert_check(
                fid in fund_map,
                f"{prefix} CRITICAL: fund_id '{fid}' not in approved fund_map.",
            )

        # 3. Valid action values
        valid_actions = {"BUY", "TOP_UP", "HOLD", "SWITCH", "WATCH"}
        for rec in recommendations:
            action = rec.get("action", "")
            assert_check(
                action in valid_actions,
                f"{prefix} Invalid action '{action}' in recommendation for '{rec.get('fund_id')}'.",
            )

        # 4. Recommendations count <= MAX_RECOMMENDATIONS
        assert_check(
            len(recommendations) <= MAX_RECOMMENDATIONS,
            f"{prefix} Too many recommendations: {len(recommendations)} > {MAX_RECOMMENDATIONS}.",
        )

        # 5. rm_message word count <= MAX_RM_MESSAGE_WORDS
        rm_message = card.get("rm_message", "")
        word_count = len(str(rm_message).split())
        assert_check(
            word_count <= MAX_RM_MESSAGE_WORDS,
            f"{prefix} rm_message too long: {word_count} words > {MAX_RM_MESSAGE_WORDS}.",
        )

        # 6. exposure_pct between 0 and 100
        exposure = card.get("exposure_pct", -1)
        assert_check(
            0.0 <= float(exposure) <= 100.0,
            f"{prefix} exposure_pct out of range: {exposure}.",
        )

        # 7. generated_at is valid ISO timestamp
        generated_at = card.get("generated_at", "")
        try:
            datetime.fromisoformat(str(generated_at).replace("Z", "+00:00"))
            valid_ts = True
        except (ValueError, TypeError):
            valid_ts = False
        assert_check(
            valid_ts,
            f"{prefix} generated_at '{generated_at}' is not a valid ISO timestamp.",
        )

        # 8. No duplicate fund_ids in recommendations
        fund_ids = [r.get("fund_id") for r in recommendations]
        assert_check(
            len(fund_ids) == len(set(fund_ids)),
            f"{prefix} Duplicate fund_ids in recommendations: {fund_ids}.",
        )

    total = passed + failed
    pass_rate = passed / total if total > 0 else 1.0

    return {
        "passed": passed,
        "failed": failed,
        "total": total,
        "pass_rate": round(pass_rate, 4),
        "failures": failures,
        "meets_threshold": pass_rate >= UNIT_TEST_PASS_RATE,
    }
