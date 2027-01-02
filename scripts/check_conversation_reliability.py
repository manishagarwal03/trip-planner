"""Offline contract probes for 5E.5A. Never calls an LLM or provider.

Default exits nonzero on a failing contract. --baseline captures known failures
without treating them as passes. Inputs are synthetic, not hosted records.
"""
import argparse
from datetime import date
import json
from decimal import Decimal
from trip_planner.models.conversation import (
    ContextUpdate, ConversationProposal, ConversationState, PendingAction,
    RouterDecision, RouterInput, TripContext,
)
from trip_planner.models.discovery import DiscoveryOption
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.structured_output import (
    combined_decision, normalize_retained_proposal, validate_context_rows,
    confirmed_itinerary_restatement,
)

TODAY = date(2027, 1, 2)

def state(**kwargs):
    return ConversationState(context=TripContext(origin="Bengaluru", origin_country="India",
        travel_scope="domestic", duration_days=5, mobility_preferences=["own car"],
        constraints={"total_budget":{"amount":"60000","currency":"INR"}}), **kwargs)

def apply(s, message, rows, actions=(), resume=False):
    p = ConversationProposal(execution_type="specialist" if actions else "direct_reply",
        actions=list(actions), intent_quote=message, reply="" if actions else "Updated.",
        material_context_change=True, resume_pending=resume, updates=rows)
    validated, rejected = validate_context_rows(p,message,context=s.context)
    intent = combined_decision(p,s.context,pending_actions=s.pending_actions,
                               validated=validated,rejected=rejected)
    decision, resumed, routing = prepare_decision(s,RouterDecision.model_validate(
        intent.model_dump(include=set(RouterDecision.model_fields))),message,TODAY,
        split=True,pre_rejected=rejected)
    return decision,resumed,routing

def row(field, values, quote):
    return dict(field=field,values=values,quote=quote)

def drive(message, quote, *, pending=False, value="5", accept=True):
    s=state(pending_actions=[PendingAction(action="discovery",required_field="max_drive_hours",
        question="What is your maximum driving time?",request="Recommend road destinations")] if pending else [])
    decision,resumed,routing=apply(s,message,[row("max_drive_hours",[value],quote)],["discovery"],pending)
    ok=(decision.context.max_drive_hours == 5 and not routing["rejected_updates"]
        and (not pending or len(resumed)==1)) if accept else (
        decision.context.max_drive_hours is None and bool(routing["rejected_updates"]))
    # Confirmed facts are invariant, and applying a proposal is side-effect free.
    return ok and decision.context.origin==s.context.origin and decision.context.constraints==s.context.constraints and s.context.max_drive_hours is None

def budget():
    s=state()
    d,_,r=apply(s,"Our total budget is ₹45,000.",[row("total_budget",["45000","INR"],"₹45,000")])
    return not r["rejected_updates"] and d.context.constraints.total_budget.amount==Decimal("45000") and d.context.constraints.total_budget.currency=="INR"

def selection():
    s=state(discoveries=[DiscoveryOption(city_or_region="Kabini",country="India",rationale="Synthetic option")],
        last_recommended_candidate="Kabini")
    m="Let's go with your recommendation. How are the road conditions?"
    d,_,r=apply(s,m,[row("destination",["Kabini"],"your recommendation")],["transport"])
    return not r["rejected_updates"] and d.context.destination=="Kabini" and d.context.destination_country=="India"

def recap():
    s=state(); s.context.destination="Kabini"
    m="Give me a concise final trip plan that I can share with my wife."
    inp=RouterInput(context=s.context,recent_messages=[],candidate_names=[],available_reports=["itinerary"],message=m,current_date=TODAY)
    p=ConversationProposal(execution_type="direct_reply",actions=["itinerary"],intent_quote=m,reply="Here is the plan.")
    fixed=combined_decision(normalize_retained_proposal(p,inp),s.context)
    return fixed.retained_view=="recap" and not fixed.reply and not fixed.context_extraction_required

def restated():
    s=state();s.context.destination="Kabini";s.context.duration_days=4
    s.context.constraints.total_budget.amount=Decimal("45000")
    m="Reduce the trip to four days and the budget to ₹45,000 without compromising the experience."
    p=ConversationProposal(execution_type="specialist",actions=["itinerary"],intent_quote=m,
        material_context_change=True,updates=[row("duration_days",["4"],"four days"),
        row("total_budget",["45000","INR"],"₹45,000")])
    v,r=validate_context_rows(p,m,context=s.context)
    inp=RouterInput(context=s.context,recent_messages=[],candidate_names=[],available_reports=[],message=m,current_date=TODAY)
    return confirmed_itinerary_restatement(p,inp,v,r)

PROBES = {
    "drive_explicit_control":lambda:drive("Within five hours of driving.","five hours of driving"),
    "drive_full_clause_control":lambda:drive("We prefer driving our own car, with a maximum journey of five hours.","We prefer driving our own car, with a maximum journey of five hours."),
    "drive_split_quote":lambda:drive("We prefer driving our own car, with a maximum journey of five hours.","maximum journey of five hours"),
    "drive_pending_digits":lambda:drive("5 hours","5 hours",pending=True),
    "drive_pending_words":lambda:drive("five hours","five hours",pending=True),
    "drive_unbound_time_rejected":lambda:drive("5 hours","5 hours",accept=False),
    "drive_wrong_number_rejected":lambda:drive("Five hours of driving.","Five hours of driving",value="6",accept=False),
    "drive_flight_time_rejected":lambda:drive("Five hours of flying.","Five hours of flying",accept=False),
    "rupee_budget_control":budget,
    "recommendation_reference_control":selection,
    "retained_summary_preflight_control":recap,
    "restated_replan_control":restated,
}

def run_probes(probes=None):
    results=[]
    for name,test in (PROBES if probes is None else probes).items():
        try:
            results.append({"id":name,"status":"pass" if test() else "fail"})
        except Exception as exc:
            # No proposal, quote, provider payload, or exception text in output.
            results.append({"id":name,"status":"error","error_type":type(exc).__name__})
    return {"mode":"offline_contract_probes","provider_calls":0,"results":results,
        "passed":sum(r["status"]=="pass" for r in results),
        "failed":sum(r["status"]=="fail" for r in results),
        "errors":sum(r["status"]=="error" for r in results)}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",action="store_true",help="Report failures without a failing exit status (errors still fail).")
    args=p.parse_args(argv)
    result=run_probes()
    print(json.dumps(result,indent=2))
    return int(bool(result["errors"] or (result["failed"] and not args.baseline)))

if __name__=="__main__":
    raise SystemExit(main())