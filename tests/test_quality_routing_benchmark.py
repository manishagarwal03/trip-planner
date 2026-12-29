"""Offline tests for the diagnostic assertions, not a live LLM evaluation."""
import json
import unittest
from types import SimpleNamespace

from scripts.benchmark_quality_routing import checks, seed_followup, specialist_scope, EXCLUDED
from trip_planner.models.conversation import ConversationState, TripContext, SpecialistInput, PendingAction


class QualityRoutingTests(unittest.TestCase):
    def test_international_good_state_and_mandatory_limit(self):
        state = ConversationState(context=TripContext(origin="Dubai", duration_days=5,
            travellers={"adults": 2, "children_count": 1, "children_ages": [9]},
            constraints={"max_flight_hours": 4, "direct_flights_only": True,
                         "excluded_countries": sorted(EXCLUDED)}))
        self.assertEqual(checks("international", state, ["discovery"], {}, [], [], ""), [])
        state.context.constraints.max_flight_hours = None
        self.assertIn("flight_constraints_not_retained", checks("international", state, ["discovery"], {}, [], [], ""))

    def test_domestic_no_inferred_party_or_flight_limit(self):
        state = ConversationState(context=TripContext(origin="Bengaluru", duration_days=4,
            notes=["domestic vacation", "within approximately five hours of driving"]))
        self.assertEqual(checks("domestic", state, ["discovery"], {}, [], [], ""), [])
        state.context.travellers = {"adults": 2, "children_count": 1}
        state.context.constraints.max_flight_hours = 5
        self.assertIn("unsupported_party_composition", checks("domestic", state, ["discovery"], {}, [], [], ""))
        self.assertIn("road_limit_misclassified_as_flight_constraint", checks("domestic", state, ["discovery"], {}, [], [], ""))

    def test_visa_missing_requires_targeted_pending_question(self):
        state = ConversationState(context=TripContext(destination="Georgia"),
            pending_actions=[PendingAction(action="visa", required_field="passport_nationalities",
                question="What passport nationality?", request="visa?")])
        self.assertEqual(checks("visa_missing", state, [], {}, [], [], "What passport nationality?"), [])
        state.pending_actions = []
        self.assertIn("visa_clarification_not_resumable", checks("visa_missing", state, [], {}, [], [], "Rephrase"))

    def test_followup_context_missing_even_if_correct_action(self):
        state = seed_followup()
        inp = SpecialistInput(context=state.context, message="Which of these?")
        scope = specialist_scope(inp)
        self.assertEqual(scope["fixture_candidates_in_prompt"], [])
        self.assertIn("followup_candidate_scope_missing", checks("followup", state, ["discovery"], {}, [],
            [{"stage": "specialist_input_scope", **scope}], ""))
        fixture = SimpleNamespace(to_crew_inputs=lambda: {"task_input": json.dumps({"compare_previous_candidates": True, "candidates": [
            {"city": "Cairo"}, {"city": "Mumbai"}, {"city": "Aosta Valley"}]})})
        scope = specialist_scope(fixture)
        self.assertEqual(checks("followup", state, ["discovery"], {}, [],
            [{"stage": "specialist_input_scope", **scope}], ""), [])

    def test_hotel_context_retention(self):
        state = ConversationState(context=TripContext(accommodation_preferences=["parking", "vegetarian breakfast"]))
        self.assertEqual(checks("hotel_preferences", state, ["hotel"], {}, [], [], ""), [])
        state.context.accommodation_preferences = []
        self.assertIn("accommodation_preferences_not_retained", checks("hotel_preferences", state, ["hotel"], {}, [], [], ""))


if __name__ == "__main__":
    unittest.main()