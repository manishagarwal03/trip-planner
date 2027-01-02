"""Property-specific activity completeness and evidence boundaries."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from trip_planner.models.conversation import Capability, ConversationState, TripContext
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.research import ResearchBudget, ResearchEvidence
from trip_planner.services.hotel_activities import activity_amenities, has_retained_activities, scoped_activity_hotel
from trip_planner.services.contextual_followup import hotel_activities_reply
from trip_planner.services.conversation_presentation import SourceFootnotes
from trip_planner.services.conversation import DATE_REFERENCE
from trip_planner.services.research import ResearchSession


def fixture():
    hotels = [HotelOption(name=name, location="Chikmagalur", rationale="Family stay",
        amenities=["Children's pool", "Plantation walks"], evidence_ids=[f"w{i}"])
        for i, name in enumerate(["Gateway", "Siri Nature Roost", "Trivik"])]
    evidence = [ResearchEvidence(evidence_id=f"w{i}", stage="chat_hotel", scope="hotel",
        kind="search", provider="test", retrieved_at="today", url=f"https://example.com/{i}")
        for i in range(3)]
    return ConversationState(context=TripContext(origin="Bengaluru", origin_country="India",
        destination="Chikmagalur", destination_country="India", duration_days=5,
        travellers={"adults":2,"children_count":1,"children_ages":[9]}),
        recent_research_subject="hotel", reports={"hotel":HotelResearchReport(hotels=hotels)},
        evidence=evidence)



def session_and_id():
    session = ResearchSession("chat_hotel", "hotel", ResearchBudget())
    data = session.record("search", {"status": "ok", "provider": "test", "retrieved_at": "today",
        "results": [{"url": "https://example.com/resort", "content": "Swimming pool and guided nature walk"}]})
    return session, data["results"][0]["evidence_id"]


class HotelActivityTests(TestCase):
    def test_facilities_not_recreational_activities(self):
        s = fixture()
        h = s.reports["hotel"].hotels[0]
        h.amenities = ["Buffet Dining", "Riverfront Views", "Air Conditioning", "Housekeeping", "Nearby safari", "Pool view", "No cycling"]
        self.assertEqual(activity_amenities(h), [])
        self.assertFalse(has_retained_activities(h, s.reports["hotel"], s.evidence))
        self.assertNotIn("Air Conditioning", hotel_activities_reply(h, SourceFootnotes()))

    def test_reuse_requires_current_evidence_and_specific_items(self):
        s = fixture()
        r = s.reports["hotel"]
        h = r.hotels[0]
        self.assertTrue(has_retained_activities(h, r, s.evidence))
        self.assertFalse(has_retained_activities(h, r, []))
        h.amenities = ["Swimming pool"]
        self.assertFalse(has_retained_activities(h, r, s.evidence))
        h.amenities += ["Games"]
        r.limitations = [DATE_REFERENCE]
        self.assertFalse(has_retained_activities(h, r, s.evidence))

    def test_scoped_report_rejects_substitution_and_stale_evidence(self):
        s = fixture()
        h = s.reports["hotel"].hotels[0].model_copy(deep=True)
        session, ref = session_and_id()
        self.assertIsNone(scoped_activity_hotel(HotelResearchReport(hotels=[h]), h.name, session))
        h.evidence_ids = [ref]
        self.assertEqual(scoped_activity_hotel(HotelResearchReport(hotels=[h]), h.name, session), h)
        with self.assertRaises(ValueError):
            scoped_activity_hotel(HotelResearchReport(hotels=[h]), "Different hotel", session)

    @skipUnless(find_spec("crewai"), "CrewAI unavailable")
    def test_insufficient_retained_activities_research_only_named_property(self):
        from trip_planner.flows.conversation import TripConversation
        s = fixture()
        s.recent_hotel_candidate = "Gateway"
        s.activity_reference_pending = True
        s.reports["hotel"].hotels[0].amenities = ["Air Conditioning", "Housekeeping"]
        old = s.reports["hotel"].model_copy(deep=True)
        calls = []
        class Runtime:
            def interpret(self, inp):
                raise AssertionError("Local clarification should not reroute")
            def research(self, action, inp):
                calls.append(action)
                assert action == Capability.HOTEL
                assert inp.research_scope == "hotel_activities"
                assert inp.retained_hotel_names == ["Gateway"]
                assert not inp.previous_findings
                session, ref = session_and_id()
                hotel = old.hotels[0].model_copy(update={"amenities": ["Swimming pool", "Guided nature walk"],
                    "evidence_ids": [ref], "price_evidence_ids": [], "estimated_nightly_price": None})
                return HotelResearchReport(hotels=[hotel]), session, {"stage": "chat_hotel"}
            def synthesize(self,*args):
                raise AssertionError("No extra synthesis")
        chat = TripConversation(Runtime())
        chat.state = s
        result = chat.ask("At the resort")
        self.assertEqual(calls, [Capability.HOTEL])
        self.assertIn("Guided nature walk", result.reply)
        self.assertNotIn("Air Conditioning", result.reply)
        self.assertEqual(chat.state.reports["hotel"], old)
        self.assertEqual(chat.state.context.destination, "Chikmagalur")