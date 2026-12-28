"""Regressions for provider-independent research contracts; no live calls."""
from datetime import date, timedelta
from importlib.util import find_spec
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts.benchmark_agent_tools import build_messages, safe_metric, run
from trip_planner.models.conversation import Capability, ConversationState, ConversationProposal, TripContext, TurnResult
from trip_planner.models.research import ResearchBudget
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.structured_output import validate_context_rows, combined_decision
from trip_planner.services.research import ResearchSession
from trip_planner.services.research_contract import required_research, evaluate, retryable, guidance
from trip_planner.services.live_research import LiveResearchSession, LiveToolPolicy
from trip_planner.services.direct_lookup import DirectLookupSession
from trip_planner.services.flight_search import FlightSearchError

TODAY = date(2026, 12, 28)


class LiteralConstraintsTests(TestCase):
    def test_observed_omitted_hard_limits_are_recovered(self):
        msg = build_messages("2027-02-15", "2027-02-19")[3][0]
        p = ConversationProposal(execution_type="specialist", actions=["itinerary"],
                                 intent_quote="Create a relaxed five-day itinerary")
        valid, rejected = validate_context_rows(p, msg, context=TripContext())
        self.assertEqual({r.field.value for r in valid.updates}, {"direct_flights_only", "max_flight_hours"})
        decision = combined_decision(p, TripContext(), validated=valid, rejected=rejected)
        d, _, diag = prepare_decision(ConversationState(), decision, msg, TODAY, split=True)
        self.assertTrue(d.context.constraints.direct_flights_only)
        self.assertEqual(d.context.constraints.max_flight_hours, 4)
        self.assertFalse(diag["rejected_updates"])

    def test_literal_constraint_overrides_inconsistent_proposal(self):
        msg = "Find flights, nonstop only, maximum 240 minutes per direction."
        p = ConversationProposal(execution_type="specialist", actions=["transport"],
            intent_quote=msg, updates=[{"field": "direct_flights_only", "values":["false"], "quote":"nonstop only"}])
        val, rejected = validate_context_rows(p, msg)
        self.assertEqual(next(r for r in val.updates if r.field.value=="direct_flights_only").values, ["true"])
        self.assertFalse(rejected)

    def test_negated_and_unrelated_phrases_not_recovered(self):
        for msg in ("Find flights, nonstop only, or connections if cheaper.",
                    "Find flights, not nonstop only, maximum 240 minutes per direction.",
                    "Find hotels, maximum 240 minutes per direction.",
                    'Find flights using the example "nonstop only".'):
            p = ConversationProposal(execution_type="specialist", actions=["itinerary"], intent_quote=msg)
            val, _ = validate_context_rows(p, msg)
            self.assertEqual(val.updates, [], msg)


class ContractTests(TestCase):
    def live(self, action=Capability.TRANSPORT, message="Compare driving time and road restrictions"):
        research = ResearchSession("chat_"+action.value, "synthetic", ResearchBudget(search_calls=2, extract_calls=1))
        start = date.today()+timedelta(days=60)
        end = start+timedelta(days=4)
        ctx = TripContext(destination_country="Georgia", start_date=start, return_date=end,
                          travellers={"adults": 2, "children_count":1})
        if action == Capability.ITINERARY:
            message = f"Consider live round-trip flights from DXB to TBS departing {start} returning {end} for 2 adults and 1 child."
        live = LiveResearchSession(research, DirectLookupSession(maps_limit=2, flight_limit=1),
            LiveToolPolicy(True,True,True,True), action, ConversationState(context=ctx), message)
        research.live = live
        return research

    def test_contracts_limited_to_selected_action_explicit_work(self):
        msgs = build_messages("2027-02-15", "2027-02-19", include_visa=True)
        self.assertEqual(required_research("hotel", msgs[1][0]), ("places",))
        self.assertEqual(required_research("transport", msgs[2][0]), ("route","search"))
        self.assertEqual(required_research("itinerary", msgs[3][0]), ("flights",))
        self.assertEqual(required_research("visa", msgs[4][0]), ("search","extract"))
        self.assertEqual(required_research("itinerary", "Plan a vacation, no flight search."), ())
        self.assertEqual(required_research("hotel", "What is a boutique hotel?"), ())

    def test_unattempted_recovery_uses_same_ledger(self):
        s = self.live()
        self.assertEqual(evaluate(s, ("route","search")), {"route":"not_attempted","search":"not_attempted"})
        self.assertEqual(retryable(s, evaluate(s, ("route","search"))), ("route","search"))
        s.recovery_allowed = frozenset({"route"})
        self.assertFalse(s.reserve("search"))
        self.assertTrue(s.live._reserve("route"))
        self.assertEqual(retryable(s, {"search":"not_attempted"}), ())

    def test_empty_response_and_failed_paid_lookup_are_not_retried(self):
        s = self.live(Capability.ITINERARY)
        ctx = s.live.conversation.context
        args = dict(origin="DXB", destination="TBS", departure_date=str(ctx.start_date),
                    return_date=str(ctx.return_date), trip_type="round_trip", adults=2, children=1)
        with patch("trip_planner.services.live_research.search_flights",
                   side_effect=FlightSearchError("PRIVATE secret URL", "http_error", 429)) as provider:
            self.assertEqual(s.live.flights(args)["status"], "error")
            self.assertEqual(evaluate(s, ("flights",)), {"flights":"failed"})
            self.assertEqual(retryable(s, {"flights":"failed"}), ())
            self.assertEqual(s.live.flights(args)["status"], "error")
            provider.assert_called_once()
        clean = safe_metric(s.live.metrics())
        self.assertEqual(clean["live_tool_events"][0]["code"], "http_error")
        self.assertEqual(clean["live_tool_events"][0]["http_status"], 429)
        self.assertNotIn("PRIVATE", json.dumps(clean))
        self.assertIn("no usable matches", guidance({"flights":"empty"}))

    def test_visa_extraction_must_be_official(self):
        s = ResearchSession("chat_visa", "Georgia", ResearchBudget(search_calls=2,extract_calls=1),visa_country="Georgia")
        s.record("search", {"status":"ok","provider":"tavily","retrieved_at":"today",
                 "results":[{"url":"https://uae.mfa.gov.ge/en/visa-information","content":"fixture"}]})
        self.assertEqual(evaluate(s, ("search","extract")), {"search":"ok","extract":"not_attempted"})
        self.assertEqual(retryable(s, evaluate(s, ("search","extract"))), ("extract",))
        s.record("extract", {"status":"ok","provider":"tavily","retrieved_at":"today",
                 "results":[{"url":"https://uae.mfa.gov.ge/en/visa-information","content":"fixture"}]})
        self.assertEqual(evaluate(s, ("search","extract")), {"search":"ok","extract":"ok"})

    def test_result_diagnostics_are_allowlisted(self):
        clean = safe_metric({"live_tool_events":[{"tool":"flights","outcome":"failed",
                       "code":"http_error","http_status":503,"provider_elapsed_seconds":0.5,
                       "url":"PRIVATE","error":"PRIVATE"}],
                            "research_requirements":{"flights":"failed","PRIVATE":"PRIVATE"}})
        self.assertNotIn("PRIVATE",json.dumps(clean))
        self.assertEqual(clean["research_requirements"],{"flights":"failed"})

    def test_selective_benchmark_setup_plus_specialist(self):
        for action in ("hotel","transport","itinerary","visa"):
            messages = build_messages(scenario=action)
            self.assertEqual([m[1] for m in messages], [None,action])

    def test_benchmark_flags_incomplete_contract(self):
        class Chat:
            direct_lookups = SimpleNamespace(metrics=lambda:{})
            def ask(self, message):
                return TurnResult(actions=["transport"],reply="not complete",
                    metrics=[{"stage":"chat_transport","research_contract_status":"incomplete",
                              "research_requirements":{"route":"failed"}}])
        with TemporaryDirectory() as d:
            path = Path(d)/"out.json"
            self.assertEqual(run(Chat(), [("test","transport",())], path)["failures"],1)
            self.assertIn("research_contract_incomplete",path.read_text())


@skipUnless(find_spec("crewai"), "Requires the project CrewAI installation")
class RuntimeIntegrationTests(TestCase):
    def test_recovery_only_uses_missing_tools_and_original_session(self):
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.models.conversation import SpecialistInput
        from trip_planner.models.transportation import TransportationReport
        from trip_planner.llm import LLMOverrides
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        calls = []
        definition = SimpleNamespace(name="chat_transport", output_model=TransportationReport,
            budget=lambda: ResearchBudget(search_calls=2, extract_calls=1),
            build_agent=lambda *a: None, build=lambda a,s: s)
        ctx = TripContext(destination="Tbilisi", destination_country="Georgia")
        state = ConversationState(context=ctx)
        msg = "Compare driving time and road restrictions."
        def execute(agent, session, inp, output, **kwargs):
            calls.append(session)
            if len(calls) == 1:
                session.reserve("search")
                session.record("search", {"status":"ok", "provider":"tavily","retrieved_at":"today",
                    "results":[{"url":"https://example.com/road","content":"fixture"}]})
            else:
                self.assertEqual(session.recovery_allowed,frozenset({"route"}))
                self.assertFalse(session.reserve("search"))
                self.assertIn("maps_experience_route",inp.research_retry_hint)
                self.assertTrue(session.live._reserve("route"))
                session.record("maps", {"status":"ok","provider":"google_maps_experience",
                    "retrieved_at":"today","origin":"A","destination":"B","travel_mode":"DRIVE",
                    "distance_meters":1000,"duration_seconds":60})
            return TransportationReport(), {"stage":"chat_transport","token_usage":{"successful_requests":1}}
        with patch("trip_planner.services.conversation_runtime.get_task_definition",return_value=definition), patch.object(runtime,"_execute",side_effect=execute):
            _, session, metric = runtime.research_with_live_tools(Capability.TRANSPORT,
                SpecialistInput(context=ctx,message=msg),DirectLookupSession(maps_limit=2),
                LiveToolPolicy(maps=True,no_model_training_confirmed=True),state)
        self.assertIs(calls[0],calls[1])
        self.assertEqual(metric["research_attempts"],2)
        self.assertEqual(metric["token_usage"]["successful_requests"],2)
        self.assertEqual(metric["research_contract_status"],"complete")
        self.assertEqual(metric["research_requirements"],{"route":"ok","search":"ok"})
        self.assertEqual(session.calls["search"],1)

    def test_flow_does_not_store_or_render_incomplete_report(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.conversation import RouterDecision
        from trip_planner.models.hotel import HotelResearchReport, HotelOption
        class FakeRuntime:
            def interpret(self, inp):
                return RouterDecision(execution_type="specialist", actions=["hotel"], intent_quote=inp.message), {"stage":"understand_turn"}
            def research(self, action, inp):
                return HotelResearchReport(hotels=[HotelOption(name="UNVERIFIED HOTEL",location="Tbilisi",rationale="fixture")]), ResearchSession("chat_hotel","test",ResearchBudget()), {
                    "stage":"chat_hotel", "research_contract_status":"incomplete", "research_requirements":{"places":"unavailable"}}
        chat = TripConversation(FakeRuntime())
        chat.state.context = TripContext(destination="Tbilisi", destination_country="Georgia")
        result = chat.ask("Compare hotels in Tbilisi using current place information.")
        self.assertIn("couldn't complete",result.reply)
        self.assertNotIn("UNVERIFIED HOTEL",result.reply)
        self.assertNotIn("hotel",chat.state.reports)