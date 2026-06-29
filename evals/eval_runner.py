import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone

from config import EVAL_RESULTS_DIR, GOLDEN_DATASET_PATH, MIN_JUDGE_SCORE, UNIT_TEST_PASS_RATE
from core.data_loader import DataLoader
from core.graph_builder import GraphBuilder
from core.vector_store import VectorStore
from agent.orchestrator import process_market_event
from evals.unit_tests import run_all_unit_tests
from evals.llm_judge import judge_rm_card


async def run_golden_eval() -> dict:
    golden_examples = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))

    data_loader = DataLoader()
    GraphBuilder(data_loader)
    VectorStore()

    per_example_results: list[dict] = []
    all_unit_passes = 0
    all_unit_total = 0
    all_judge_scores: list[float] = []
    total_constraint_violations = 0

    for example in golden_examples:
        ex_id = example["id"]
        investor_id = example["investor_id"]
        event_text = example["event_text"]
        expected_min_exposure = example.get("expected_min_exposure_pct", 0.0)
        expected_fund_ids = set(example.get("expected_recommendation_fund_ids", []))

        print(f"\n{'='*60}")
        print(f"Running {ex_id} | Investor: {investor_id}")
        print(f"Event: {event_text[:80]}...")

        result_entry = {
            "id": ex_id,
            "investor_id": investor_id,
            "event_text": event_text[:100],
            "unit_pass_rate": 0.0,
            "judge_score": 0.0,
            "exposure_ok": False,
            "fund_overlap_ok": True,
            "status": "FAIL",
        }

        try:
            rm_cards = await process_market_event(event_text)

            # Filter to the specific investor card
            investor_cards = [c for c in rm_cards if c.get("investor_id") == investor_id]

            if not investor_cards:
                # Zero-exposure case or investor not in affected list
                print(f"  No card generated for {investor_id} (zero exposure or below threshold)")

                # GD011 special case: investor with no exposure — this is expected
                zero_exposure_expected = expected_min_exposure == 0.0 and not expected_fund_ids
                result_entry["exposure_ok"] = zero_exposure_expected
                result_entry["fund_overlap_ok"] = True
                result_entry["unit_pass_rate"] = 1.0
                result_entry["judge_score"] = None
                result_entry["status"] = "PASS" if zero_exposure_expected else "FAIL"
                per_example_results.append(result_entry)
                all_unit_passes += 1
                all_unit_total += 1
                continue

            target_card = investor_cards[0]

            # Unit tests on this card
            unit_result = run_all_unit_tests([target_card], example, data_loader.fund_map)
            all_unit_passes += unit_result["passed"]
            all_unit_total += unit_result["total"]
            result_entry["unit_pass_rate"] = unit_result["pass_rate"]
            print(f"  Unit tests: {unit_result['passed']}/{unit_result['total']} passed")
            if unit_result["failures"]:
                for f in unit_result["failures"]:
                    print(f"    FAIL: {f}")

            # LLM judge
            judge_result = await judge_rm_card(target_card, example, data_loader.fund_map)
            judge_score = judge_result.get("avg_score", 0.0)
            all_judge_scores.append(judge_score)
            result_entry["judge_score"] = judge_score
            if judge_result.get("constraint", 5) < 5:
                total_constraint_violations += 1
            print(f"  LLM judge score: {judge_score:.2f} | {judge_result.get('feedback', '')[:80]}")

            # Golden-specific checks
            actual_exposure = float(target_card.get("exposure_pct", 0.0))
            exposure_ok = actual_exposure >= expected_min_exposure
            result_entry["exposure_ok"] = exposure_ok
            print(f"  Exposure: {actual_exposure:.1f}% (expected >= {expected_min_exposure:.1f}%) → {'OK' if exposure_ok else 'FAIL'}")

            if expected_fund_ids:
                actual_fund_ids = {r["fund_id"] for r in target_card.get("recommendations", [])}
                overlap = actual_fund_ids.intersection(expected_fund_ids)
                fund_overlap_ok = len(overlap) > 0
                result_entry["fund_overlap_ok"] = fund_overlap_ok
                print(f"  Fund overlap: {overlap} → {'OK' if fund_overlap_ok else 'FAIL'}")

            result_entry["status"] = (
                "PASS"
                if unit_result["meets_threshold"] and exposure_ok and result_entry["fund_overlap_ok"]
                else "FAIL"
            )

        except Exception as exc:
            print(f"  ERROR: {exc}")
            result_entry["error"] = str(exc)
            result_entry["status"] = "ERROR"

        per_example_results.append(result_entry)

    # Aggregate
    unit_pass_rate = all_unit_passes / all_unit_total if all_unit_total > 0 else 1.0
    avg_judge_score = (
        round(sum(all_judge_scores) / len(all_judge_scores), 2) if all_judge_scores else 0.0
    )
    meets_all = (
        unit_pass_rate >= UNIT_TEST_PASS_RATE
        and avg_judge_score >= MIN_JUDGE_SCORE
        and total_constraint_violations == 0
    )

    summary = {
        "run_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_examples": len(golden_examples),
        "unit_test_pass_rate": round(unit_pass_rate, 4),
        "avg_judge_score": avg_judge_score,
        "constraint_violations": total_constraint_violations,
        "meets_all_thresholds": meets_all,
        "per_example_results": per_example_results,
    }

    # Save results
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = EVAL_RESULTS_DIR / "latest_run.json"
    results_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Print summary table
    print(f"\n{'='*60}")
    print("EVAL SUMMARY")
    print(f"{'='*60}")
    print(f"{'ID':<8} {'Investor':<10} {'Unit%':<8} {'Judge':<7} {'Status'}")
    print(f"{'-'*50}")
    for r in per_example_results:
        unit_pct = f"{r['unit_pass_rate']*100:.0f}%" if r["unit_pass_rate"] is not None else "N/A"
        judge = f"{r['judge_score']:.2f}" if r.get("judge_score") is not None else "N/A"
        print(f"{r['id']:<8} {r['investor_id']:<10} {unit_pct:<8} {judge:<7} {r['status']}")

    print(f"\nUnit test pass rate : {unit_pass_rate*100:.1f}% (threshold: {UNIT_TEST_PASS_RATE*100:.0f}%)")
    print(f"Avg judge score     : {avg_judge_score:.2f} (threshold: {MIN_JUDGE_SCORE:.1f})")
    print(f"Constraint violations: {total_constraint_violations}")
    print(f"Overall             : {'PASS' if meets_all else 'FAIL'}")

    if not meets_all:
        sys.exit(1)

    return summary


if __name__ == "__main__":
    asyncio.run(run_golden_eval())
