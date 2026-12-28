import json
import unittest
from datetime import date, timedelta

from trip_planner.models.conversation import ConversationState, RouterDecision, TripContext
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.lookup_policy import validate_lookup, LookupClarification
from trip_planner.services.direct_lookup import DirectLookupSession


def proposal(kind, params, quote, action="transport", mode="direct_render"):
    return RouterDecision(execution_type="tool", tool_name=kind,
                          tool_arguments=json.dumps(params), response_mode=mode,
                          intent_quote=quote, actions=[action])


class LookupPolicyTests(unittest.TestCase):
    def test_route_from_user_and_context_not_intent_regex(self):
        state = ConversationState(context=TripContext(base_city="Tbilisi", destination_country="Georgia"))
        message = "How long to drive from our base to Kazbegi?"
        p = proposal("route", {"origin": "Tbilisi, Georgia", "destination": "Kazbegi, Georgia",
                               "travel_mode": "DRIVE"}, message)
        lookup = validate_lookup(p, state, message, ["route"])
        self.assertEqual(lookup.params.origin, "Tbilisi, Georgia")

    def test_reject_guessed_city_and_wrong_quote(self):
        msg = "How long to drive from Tbilisi to Kazbegi?"
        p = proposal("route", {"origin": "Tbilisi", "destination": "Paris"}, msg)
        with self.assertRaises(LookupClarification):
            validate_lookup(p, ConversationState(), msg, ["route"])
        p = proposal("route", {"origin": "Tbilisi", "destination": "Kazbegi"}, "made up")
        with self.assertRaises(LookupClarification):
            validate_lookup(p, ConversationState(), msg, ["route"])

    def test_places_uses_public_location_and_model_category(self):
        msg = "Where can we eat vegetarian food in Tbilisi?"
        p = proposal("places", {"query": "vegetarian restaurants in Tbilisi",
                                 "location": "Tbilisi"}, msg, "itinerary")
        lookup = validate_lookup(p, ConversationState(), msg, ["places"])
        self.assertEqual(lookup.action.value, "itinerary")
        with self.assertRaises(LookupClarification):
            validate_lookup(p, ConversationState(), msg, [])

    def test_flights_require_grounded_codes_dates_counts_and_apply_constraints(self):
        when = date.today() + timedelta(days=60)
        end = when + timedelta(days=4)
        ctx = TripContext(destination_country="Georgia", start_date=when,
                          travellers={"adults": 2, "children_count": 1},
                          constraints={"direct_flights_only": True, "max_flight_hours": 4})
        state = ConversationState(context=ctx)
        msg = f"Find flights from DXB to TBS on {when}, returning {end}."
        args = {"origin": "DXB", "destination": "TBS", "departure_date": str(when),
                "return_date": str(end), "trip_type": "round_trip",
                "adults": 2, "children": 1, "nonstop_only": False,
                "max_journey_minutes": 300}
        lookup = validate_lookup(proposal("flights", args, msg), state, msg, ["flights"])
        self.assertTrue(lookup.params.nonstop_only)
        self.assertEqual(lookup.params.max_journey_minutes, 240)
        for key, value in [("destination", "EVN"), ("children", 0), ("return_date", None)]:
            with self.subTest(key=key):
                with self.assertRaises(LookupClarification):
                    validate_lookup(proposal("flights", args | {key: value}, msg), state, msg, ["flights"])

    def test_model_owns_execution_decision(self):
        msg = "Can you explain what a visa is?"
        p = RouterDecision(execution_type="direct_reply", reply="A visa is an entry authorization.")
        decision, _, _ = prepare_decision(ConversationState(), p, msg, date.today())
        self.assertEqual(decision.actions, [])
        self.assertIn("entry authorization", decision.reply)
        msg = "Some unusual request to compare options."
        p = RouterDecision(execution_type="specialist", actions=["hotel"], intent_quote=msg)
        decision, _, _ = prepare_decision(ConversationState(), p, msg, date.today())
        self.assertEqual([a.value for a in decision.actions], ["hotel"])

    def test_available_tools_reflect_budget(self):
        session = DirectLookupSession(flight_limit=1, maps_limit=1, matrix_element_limit=3)
        self.assertEqual(session.available_tools(), ["places", "route", "flights"])
        session.calls["flights"] = 1
        session.calls["route"] = 1
        self.assertEqual(session.available_tools(), [])

    def test_schema_flat_and_validated(self):
        schema = RouterDecision.model_json_schema()
        for field in ("execution_type", "tool_name", "tool_arguments", "response_mode"):
            self.assertEqual(schema["properties"][field]["type"], "string")
        with self.assertRaises(ValueError):
            RouterDecision(execution_type="anything")


if __name__ == "__main__":
    unittest.main()