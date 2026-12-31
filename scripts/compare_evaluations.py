"""Compare a release regression or historical optimization against the matching 4C baseline."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

MATCH_FIELDS = (
    "dataset_version", "dataset_sha256", "reference_date", "execution_date",
    "profile", "provider", "model", "router_provider", "router_model", "max_iter",
    "judge_enabled", "judge_transport", "judge_provider", "judge_model",
    "maps_limit", "flight_limit", "matrix_element_limit",
)
VERDICTS = {"fail": 0, "unverified": 1, "partial": 2, "pass": 3}
DIMENSIONS = {"correctness", "faithfulness", "constraints", "relevance", "completeness", "user_experience"}


def _rows(artifact):
    rows = artifact["turns"]
    indexed = {(r["case"], r["turn"]): r for r in rows}
    if (not artifact.get("completed") or len(rows) != artifact["planned_turns"]
            or len(rows) != len(indexed) or not rows
            or set(artifact["cases"]) != {r["case"] for r in rows}):
        raise ValueError("Artifact must contain a completed, nonempty run with unique turns.")
    return indexed


def _checks(row):
    return Counter((c["group"], c["target"], c["status"]) for c in row["checks"])


def _synthesis(row):
    return [m for m in row["metrics"] if m["stage"] == "chat_synthesis"]


def _judge(row):
    judge = row["judge"]
    if judge["status"] != "evaluated" or set(judge["dimensions"]) != DIMENSIONS:
        raise ValueError("All compared turns require a complete judge review.")
    ratings = {("dimension", name): value["verdict"] for name, value in judge["dimensions"].items()}
    for criterion in judge["criteria"]:
        key = ("criterion", criterion["index"], criterion["dimension"], criterion["critical"])
        if key in ratings:
            raise ValueError("Duplicate judge criterion.")
        ratings[key] = criterion["verdict"]
    if any(v not in (*VERDICTS, "not_applicable") for v in ratings.values()):
        raise ValueError("Unknown judge verdict.")
    return ratings


def _performance(rows):
    stages = [m for r in rows for m in _synthesis(r) if m.get("synthesis_attempts", 0)]
    times = [m["elapsed_seconds"] for m in stages]
    reported = [m.get("token_usage", {}).get("total_tokens") for m in stages]
    totals_complete = (bool(stages) and all(isinstance(v, (int, float)) and v > 0 for v in reported)
                       and not any(m.get("unreported_usage_attempts") for m in stages))
    return {
        "turns": len(rows),
        "production_seconds": round(sum(r["elapsed_seconds"] for r in rows), 3),
        "production_reported_tokens": sum(m.get("token_usage", {}).get("total_tokens", 0)
                                          for r in rows for m in r["metrics"]),
        "synthesis_attempts": sum(m["synthesis_attempts"] for m in stages),
        "synthesis_seconds": round(sum(times), 3),
        "synthesis_median_seconds": round(median(times), 3) if times else None,
        "synthesis_reported_tokens": sum(v for v in reported if isinstance(v, (int, float))),
        "synthesis_token_usage_complete": totals_complete,
        "synthesis_fallbacks": sum(m.get("synthesis_status") == "fallback" for r in rows for m in _synthesis(r)),
    }


def _concierge(rows):
    stages = [m for r in rows for m in r["metrics"]
              if m["stage"] == "understand_turn" and m.get("structured_attempts", 0)]
    prompts = [m.get("token_usage", {}).get("prompt_tokens") for m in stages]
    chars = [m.get("instruction_chars") for m in stages]
    payloads = [m.get("input_payload_chars") for m in stages]
    complete = (bool(stages) and all(isinstance(v, (int, float)) and v > 0
                for v in prompts + chars + payloads)
                and not any(m.get("unreported_usage_attempts") for m in stages))
    return {
        "concierge_attempts": sum(m["structured_attempts"] for m in stages),
        "concierge_prompt_tokens": sum(v for v in prompts if isinstance(v, (int, float))),
        "concierge_instruction_chars": sum(v for v in chars if isinstance(v, (int, float))),
        "concierge_payload_chars": sum(v for v in payloads if isinstance(v, (int, float))),
        "concierge_seconds": round(sum(m["elapsed_seconds"] for m in stages), 3),
        "concierge_usage_complete": complete,
    }


def compare(baseline, candidate):
    mismatch = [k for k in MATCH_FIELDS if k not in baseline or k not in candidate or baseline[k] != candidate[k]]
    if mismatch:
        raise ValueError("Incompatible evaluation configuration: " + ", ".join(mismatch))
    if baseline["profile"] != "web_only" or not baseline["judge_enabled"]:
        raise ValueError("Comparison requires judged web-only evaluations.")
    if (baseline.get("synthesis_profile", "baseline") != "baseline"
            or baseline.get("prompt_profile", "baseline") != "baseline"):
        raise ValueError("Expected unmodified baseline profiles.")
    synthesis = candidate.get("synthesis_profile", "baseline")
    prompt = candidate.get("prompt_profile", "baseline")
    if (synthesis, prompt) == ("router", "baseline"):
        experiment = "synthesis"
        if (candidate.get("synthesis_provider"), candidate.get("synthesis_model")) != (candidate["router_provider"], candidate["router_model"]):
            raise ValueError("Candidate synthesis metadata does not match its router.")
        if (candidate["synthesis_provider"], candidate["synthesis_model"]) == (baseline["provider"], baseline["model"]):
            raise ValueError("Candidate and baseline use the same synthesis model.")
    elif (synthesis, prompt) == ("baseline", "compact"):
        experiment = "concierge_prompt"
        if (candidate.get("synthesis_provider"), candidate.get("synthesis_model")) != (baseline["provider"], baseline["model"]):
            raise ValueError("Prompt experiment must retain baseline synthesis model.")
    elif (synthesis, prompt) == ("baseline", "baseline"):
        experiment = "release_regression"
        if (candidate.get("synthesis_provider", candidate["provider"]),
                candidate.get("synthesis_model", candidate["model"])) != (baseline["provider"], baseline["model"]):
            raise ValueError("Release regression must retain baseline synthesis model.")
    else:
        raise ValueError("Expected baseline release configuration or one historical optimization profile.")
    before, after = _rows(baseline), _rows(candidate)
    cases = set(candidate["cases"])
    if not cases <= set(baseline["cases"]) or set(after) != {k for k in before if k[0] in cases}:
        raise ValueError("Candidate must contain every turn of the selected baseline cases.")

    if experiment == "release_regression" and set(after) != set(before):
        raise ValueError("Release regression requires the complete baseline scope.")

    issues, unresolved = [], 0
    for key, new in after.items():
        old = before[key]
        def issue(code, target=None):
            issues.append({"case": key[0], "turn": key[1], "issue": code, **({"target": target} if target else {})})
        if (old["status"] != "pass" or new["status"] != "pass"
                or not old["checks"] or _checks(old) != _checks(new)
                or any(c["status"] != "pass" for c in new["checks"])):
            issue("deterministic_regression_or_incomplete")
        if new["actions"] != old["actions"]:
            issue("changed_actions")
        if set(new["health"]) - set(old["health"]):
            issue("new_health_signal")
        old_stages, new_stages = _synthesis(old), _synthesis(new)
        if (len(old_stages) != len(new_stages)
                or [m.get("synthesis_attempts") for m in old_stages] != [m.get("synthesis_attempts") for m in new_stages]):
            issue("changed_synthesis_coverage")
        for a, b in zip(old_stages, new_stages):
            if a.get("synthesis_status") == "applied" and b.get("synthesis_status") != "applied":
                issue("synthesis_no_longer_applied")
        if experiment in {"concierge_prompt", "release_regression"}:
            def attempts(row, name):
                return sum(m.get(name, 0) for m in row["metrics"] if m["stage"] == "understand_turn")
            old_attempts, new_attempts = attempts(old, "structured_attempts"), attempts(new, "structured_attempts")
            if bool(old_attempts) != bool(new_attempts):
                issue("changed_concierge_coverage")
            if new_attempts > old_attempts or attempts(new, "failed_structured_attempts") > attempts(old, "failed_structured_attempts"):
                issue("additional_concierge_retry")
        previous, current = _judge(old), _judge(new)
        if previous.keys() != current.keys():
            issue("changed_judge_criteria")
        for criterion, verdict in current.items():
            prior = previous.get(criterion)
            target = ":".join(map(str, criterion))
            if verdict == "fail":
                issue("judge_failure", target)
            elif prior is not None and (
                (prior == "not_applicable") != (verdict == "not_applicable")
                or (prior in VERDICTS and verdict in VERDICTS and VERDICTS[verdict] < VERDICTS[prior])
            ):
                issue("judge_downgrade_or_changed_applicability", target)
            if criterion[0] == "criterion" and criterion[-1] is True and verdict != "pass":
                unresolved += 1

    old_perf = _performance([before[k] for k in after])
    new_perf = _performance(list(after.values()))
    savings = (round(100 * (1 - new_perf["synthesis_seconds"] / old_perf["synthesis_seconds"]), 2)
               if old_perf["synthesis_seconds"] else None)
    old_perf.update(_concierge([before[k] for k in after]))
    new_perf.update(_concierge(list(after.values())))
    quality_gate = not issues
    faster = savings is not None and savings > 0 and new_perf["synthesis_fallbacks"] <= old_perf["synthesis_fallbacks"]
    prompt_savings = (round(100 * (1 - new_perf["concierge_prompt_tokens"] / old_perf["concierge_prompt_tokens"]), 2)
                      if old_perf["concierge_usage_complete"] and new_perf["concierge_usage_complete"]
                      and old_perf["concierge_prompt_tokens"] else None)
    compact_smaller = (prompt_savings is not None and prompt_savings > 0
                       and new_perf["concierge_instruction_chars"] + new_perf["concierge_payload_chars"]
                       < old_perf["concierge_instruction_chars"] + old_perf["concierge_payload_chars"])
    improvement = (True if experiment == "release_regression" else
                   faster if experiment == "synthesis" else compact_smaller)
    return {
        "experiment": experiment,
        "accuracy_regression_gate_passed": quality_gate,
        "measured_synthesis_faster": faster,
        "eligible_for_manual_review": quality_gate and improvement,
        "measured_concierge_prompt_smaller": compact_smaller,
        "concierge_prompt_token_reduction_pct": prompt_savings,
        "full_baseline_scope": set(after) == set(before),
        "critical_criteria_not_passed": unresolved,
        "issues": issues,
        "matched_baseline": old_perf,
        "candidate": new_perf,
        "synthesis_time_reduction_pct": savings,
        "limitations": "Separate runs include stochastic research and judging. No proof of factual accuracy; manually inspect answers and verify critical claims. No automatic promotion.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["eligible_for_manual_review"] else 1


if __name__ == "__main__":
    raise SystemExit(main())