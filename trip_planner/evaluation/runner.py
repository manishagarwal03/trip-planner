"""Run ordered evaluation conversations and save diagnostic-only checkpoints."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

from trip_planner.evaluation.deterministic import ACTIONS, TOOLS, count, number, evaluate_turn
from trip_planner.evaluation.judge import history_entry, is_research, judge_summary, live_or_uncertain

STAGES = {"understand_turn", "extract_context", "turn", "chat_synthesis"} | {
    "chat_" + a for a in ACTIONS} | {"direct_" + k for k in TOOLS}
TOKENS = ("total_tokens", "prompt_tokens", "completion_tokens", "cached_prompt_tokens",
          "cache_creation_tokens", "reasoning_tokens", "successful_requests")
NUMERIC = ("elapsed_seconds", "structured_attempts", "failed_structured_attempts",
           "unreported_usage_attempts", "research_unreported_attempts", "research_attempts",
           "evidence_count", "provider_attempts", "synthesis_attempts",
           "input_payload_chars", "instruction_chars")
FLAGS = ("failed", "research_reused", "context_handled_inline", "live_content_used",
         "research_recovery_failed", "retained_report_preserved", "origin_country_researched", "activity_details_missing",
         "budget_estimate_complete")
ROUTING_FLAGS = ("intent_guard_used", "context_extraction_failed", "context_optional_fallback",
                 "context_extraction_required", "context_extraction_performed",
                 "context_handled_inline", "research_reused", "lookup_rejected", "origin_country_researched", "presentation_takeaway")

def safe_metrics(metrics):
    # Strict allowlist: no arbitrary model-produced strings, source IDs,
    # URLs, payloads, context values, or provider result content.
    result = []
    for m in metrics:
        item = {"stage": m.get("stage") if m.get("stage") in STAGES else "other"}
        for key in NUMERIC:
            if number(m.get(key)):
                item[key] = m[key]
        for key in FLAGS:
            if type(m.get(key)) is bool:
                item[key] = m[key]
        for key, allowed in (("synthesis_status", {"applied","fallback","skipped"}),
                             ("synthesis_reason", {"input_too_long","draft_contains_link","provider_error",
                                 "invalid_response","invalid_json","invalid_schema","invalid_presentation","citation_mismatch",
                                 "new_numeric_claim","missing_or_reordered_label","missing_qualification",
                                 "unexpected_alternative","invalid_table_marker","missing_takeaway","restricted_or_incomplete","deterministic_budget","deterministic_retained"}),
                             ("research_contract_status", {"complete","incomplete"}),
                             ("budget_assessment", {"unknown","exceeds","within_estimate","may_exceed"}),
                             ("research_scope", {"hotel_compare", "budget_estimate", "activities_only", "hotel_activities"}),
                             ("reference_outcome", {"hotel_pick", "hotel_activities", "budget_recap", "activity_scope_needed", "activity_destination", "value_unresolved", "hotel_reference", "reference_unclear", "recap", "recap_unavailable", "comparison_offer", "accepted_hotel_offer"}),
                             ("status", {"ok","empty","partial","error","failed","denied","unavailable","invalid_arguments"})):
            if m.get(key) in allowed:
                item[key] = m[key]
        if isinstance(m.get("token_usage"), dict):
            item["token_usage"] = {k: m["token_usage"][k] for k in TOKENS if number(m["token_usage"].get(k))}
        for key in ("tool_calls", "tool_denied", "tool_failures", "agent_live_calls",
                    "agent_live_denied", "agent_live_failures"):
            if isinstance(m.get(key), dict):
                item[key] = {k: count(v) for k, v in m[key].items() if k in (*TOOLS, "maps")}
        result.append(item)
    return result

def safe_routing(routing):
    out = {k: routing[k] for k in ROUTING_FLAGS if type(routing.get(k)) is bool}
    for key, allowed in (("execution_type", {"direct_reply","clarification","tool","specialist"}),
                         ("direct_lookup", set(TOOLS)),
                         ("research_scope", {"hotel_compare", "budget_estimate", "activities_only", "hotel_activities"}),
                             ("reference_outcome", {"hotel_pick", "hotel_activities", "budget_recap", "activity_scope_needed", "activity_destination", "value_unresolved", "hotel_reference", "reference_unclear", "recap", "recap_unavailable", "comparison_offer", "accepted_hotel_offer"}),
                         ("synthesis_status", {"applied","fallback","skipped"})):
        if routing.get(key) in allowed:
            out[key] = routing[key]
    if type(routing.get("presentation_table_count")) is int and 0 < routing["presentation_table_count"] <= 4:
        out["presentation_table_count"] = routing["presentation_table_count"]
    for key, limit in (("presentation_link_groups", 30), ("presentation_chart_count", 4)):
        if type(routing.get(key)) is int and 0 <= routing[key] <= limit:
            out[key] = routing[key]
    # Expected context fields are available via the evaluated checks, not
    # arbitrary field/rejection text from a model.
    for key in ("rejected_updates", "applied_fields", "blocked", "invalidated_reports"):
        if isinstance(routing.get(key), list):
            out[key + "_count"] = len(routing[key])
    return out

def safe_budget(budget):
    if not isinstance(budget, dict):
        return {}
    out = {k: count(budget[k]) for k in ("maps_limit","flight_limit","matrix_elements",
           "matrix_element_limit","estimated_flight_credits") if k in budget}
    for key in ("calls", "denied"):
        if isinstance(budget.get(key), dict):
            out[key] = {k: count(v) for k, v in budget[key].items() if k in TOOLS}
    return out

def context_snapshot(chat):
    return chat.state.context.model_dump(mode="json")

def summary(rows, planned_turns, elapsed, *, judge_enabled=False):
    turn_status = Counter(r["status"] for r in rows)
    checks = Counter(c["status"] for r in rows for c in r.get("checks", []))
    health = Counter(h for r in rows for h in r.get("health", []))
    totals = Counter()
    stages = {}
    groups = {}
    tool_attempts = Counter()
    for r in rows:
        for key, data in r.get("tools", {}).items():
            tool_attempts[key] += data["attempts"]
        for c in r.get("checks", []):
            groups.setdefault(c["group"], Counter())[c["status"]] += 1
        for m in r.get("metrics", []):
            totals.update(m.get("token_usage", {}))
            stage = stages.setdefault(m["stage"], {"elapsed_seconds":0.0,"reported_tokens":0,"reported_llm_requests":0})
            stage["elapsed_seconds"] += m.get("elapsed_seconds", 0)
            stage["reported_tokens"] += m.get("token_usage", {}).get("total_tokens", 0)
            stage["reported_llm_requests"] += m.get("token_usage", {}).get("successful_requests", 0)
    for stage in stages.values():
        stage["elapsed_seconds"] = round(stage["elapsed_seconds"], 3)
    denominator = sum(checks.values())
    clean_turns = sum(r["status"] == "pass" and not r.get("health") for r in rows)
    by_case = {}
    for record in rows:
        by_case.setdefault(record.get("case", "unknown"), Counter())[record["status"]] += 1
    output = {"planned_turns":planned_turns, "recorded_turns":len(rows),
            "executed_turns":sum(turn_status[s] for s in ("pass","fail","unverified","error")),
            "clean_turns": clean_turns,
            "deterministic_gate_passed": len(rows) == planned_turns and clean_turns == planned_turns,
            "case_status":{key:dict(value) for key,value in by_case.items()},
            "turn_status":{s:turn_status[s] for s in ("pass","fail","unverified","error","skipped")},
            "check_status":{s:checks[s] for s in ("pass","fail","unverified")},
            "deterministic_check_pass_rate_pct":round(100*checks["pass"]/denominator, 2) if denominator else None,
            "checks_by_group":{k:dict(v) for k,v in groups.items()},
            "health_signals":dict(health),
            "tool_attempts":dict(tool_attempts), "reported_token_usage":dict(totals),
            "stage_metrics":stages, "elapsed_seconds":round(elapsed,3),
            "quality_status":"not_evaluated",
            "limitations":"Check pass rate counts unverified checks in the denominator; skipped/error turns are separate. Reported usage may omit failed calls. Health signals and provider attempts are not an answer-quality score."}

    if judge_enabled:
        output["quality_evaluation"] = judge_summary(rows)
        output["quality_status"] = (
            "evaluated" if output["quality_evaluation"]["turn_status"].get("evaluated", 0) == planned_turns
            else "incomplete")
        output["production_turn_elapsed_seconds"] = round(sum(r.get("elapsed_seconds",0) for r in rows),3)
    return output

def write_checkpoint(path, header, rows, complete, elapsed, budget):
    # Atomic replacement and private file mode. No transcript is saved.
    payload = {**header, "completed": complete, "turns": rows,
               "shared_lookup_budget": safe_budget(budget),
               "summary":summary(rows, header["planned_turns"], elapsed, judge_enabled=header.get("judge_enabled", False))}
    temp = path.with_suffix(".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temp, path)
    return payload

def run_cases(cases, chat_factory, budget_snapshot, save, *, progress=None, judge=None):
    """Use each case's fresh conversation; stop that case after an exception.

    save(rows, completed, elapsed, budget) is invoked initially, after every
    turn and on interruption. No provider result is passed to the saver.
    """
    started = perf_counter()
    rows = []
    def checkpoint(complete=False):
        return save(rows, complete, perf_counter()-started, budget_snapshot())
    checkpoint()
    try:
        for case in cases:
            chat = None
            aborted = False
            judge_history = []
            judge_tainted = False
            case_research = False
            for turn in case.turns:
                record = {"case":case.id, "turn":turn.id, "profile":case.profile}
                begin = perf_counter()
                production_elapsed = None
                if aborted:
                    record.update(status="skipped", reason="earlier_case_error", checks=[], metrics=[], quality_status="not_evaluated")
                else:
                    try:
                        if chat is None:
                            chat = chat_factory(case)
                        before = context_snapshot(chat)
                        budget_before = safe_budget(budget_snapshot())
                        result = chat.ask(turn.message)
                        after = context_snapshot(chat)
                        budget_after = safe_budget(budget_snapshot())
                        actions = [str(a) for a in result.actions]
                        evaluated = evaluate_turn(turn.expect, actions=actions, before=before, after=after,
                            metrics=result.metrics, routing=result.routing, budget_before=budget_before,
                            budget_after=budget_after, profile=case.profile)
                        record.update(evaluated, actions=[a if a in ACTIONS else "unknown" for a in actions],
                                      allowed_action_sets=turn.expect.allowed_action_sets,
                                      routing=safe_routing(result.routing), metrics=safe_metrics(result.metrics))
                        production_elapsed = round(perf_counter()-begin,3)
                        if judge is not None:
                            # Isolate all judge failures from deterministic results.
                            try:
                                judge_tainted = judge_tainted or live_or_uncertain(case.profile, result, evaluated)
                                case_research = case_research or is_research(result, evaluated)
                                if judge_tainted:
                                    record["judge"] = {"status":"skipped", "reason":"live_or_uncertain_provenance"}
                                    judge_history.clear()
                                else:
                                    record["judge"] = judge.assess(turn, result, before=before, after=after,
                                        history=judge_history, research=case_research)
                                    judge_history.extend(history_entry(turn, result))
                            except Exception:
                                record["judge"] = {"status":"error", "reason":"judge_execution_error"}
                                judge_tainted = True
                                judge_history.clear()
                            record["quality_status"] = record["judge"]["status"]
                        # result.reply, result.sources, snapshots and reports
                        # remain in memory and are never written to artifacts.
                        del result
                    except Exception as exc:
                        record.update(status="error", error_type=type(exc).__name__,
                                      checks=[], metrics=[], quality_status="not_evaluated")
                        aborted = True
                if judge is not None and "judge" not in record:
                    record["judge"] = {"status":"skipped", "reason":"production_turn_not_executed"}
                    record["quality_status"] = "skipped"
                record["elapsed_seconds"] = production_elapsed if production_elapsed is not None else round(perf_counter()-begin,3)
                rows.append(record)
                checkpoint()
                if progress:
                    progress(record)
        return checkpoint(True)
    except KeyboardInterrupt:
        checkpoint(False)
        raise