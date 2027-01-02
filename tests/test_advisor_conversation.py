"""Optional questions should advance the conversation, not restart it."""
import unittest

from trip_planner.services.response_synthesis import advisor_question, optional_follow_up_allowed


class AdvisorConversationTests(unittest.TestCase):
    def test_explicit_shareable_closure_drops_optional_question(self):
        for message in (
            "Give me a shareable itinerary",
            "Give me a summary I can forward",
            "Just the final plan",
            "No more questions",
        ):
            with self.subTest(message=message):
                self.assertFalse(optional_follow_up_allowed(message))
                self.assertEqual(advisor_question("Would you like hotel options?", message), "")

    def test_completed_view_does_not_repeat_generic_offer(self):
        for kind, question in (
            ("costs", "Would you like a cost breakdown?"),
            ("hotels", "Would you like me to suggest hotel options?"),
            ("hotel_comparison", "Shall I compare these resorts?"),
        ):
            with self.subTest(kind=kind):
                self.assertEqual(advisor_question(question, "Thanks", completed_views=[kind]), "")
                self.assertEqual(advisor_question(question, "Thanks"), question)

    def test_specific_next_steps_are_preserved(self):
        for q in (
            "Would you like me to suggest cheaper hotels?",
            "Would you like a revised cost breakdown?",
            "Would you like me to compare resorts with a pool?",
            "Which dates should I check for hotel availability?",
        ):
            self.assertEqual(advisor_question(q, "Compare resorts",
                completed_views=["hotels", "hotel_comparison", "costs"]), q)

    def test_known_dates_are_not_reasked_but_unknown_dates_are(self):
        q = "Could you share your exact travel dates?"
        self.assertEqual(advisor_question(q, "Find hotels",
            context={"start_date":"2027-02-01", "return_date":"2027-02-05"}), "")
        self.assertEqual(advisor_question(q, "Find hotels",
            context={"start_date":"2027-02-01"}), q)

    def test_known_trip_budget_does_not_imply_a_hotel_budget(self):
        context = {"constraints":{"total_budget":{"amount":60000,"currency":"INR"}}}
        self.assertEqual(advisor_question("What is your total budget?", "Find hotels", context=context), "")
        q = "What is your budget per night?"
        self.assertEqual(advisor_question(q, "Find hotels", context=context), q)

    def test_generic_closing_offer_is_removed(self):
        self.assertEqual(advisor_question("Would you like me to help with anything else?", "Thanks"), "")


class TableFramingTests(unittest.TestCase):
    def test_only_empty_lead_is_removed(self):
        from trip_planner.models.presentation import PresentationTable
        from trip_planner.services.advisor_presentation import compact_table_framing
        table = PresentationTable(kind="hotels", columns=["Stay", "Location", "Details"],
            rows=[["A", "Kabini", "Parking not verified."], ["B", "Kabini", "INR 7000 per person."]])
        body = table.markdown() + "\n\n**Bottom line:** Confirm room occupancy."
        self.assertEqual(compact_table_framing("Here are the hotel options.\n\n"+body, [table]), body)
        for lead in ("A is my pick, subject to parking confirmation.", "Rates are per person.", "**Where to stay**"):
            original = lead+"\n\n"+body
            self.assertEqual(compact_table_framing(original, [table]), original)
        original = "Here are the hotel options.\n\n"+body+"\n\n"+table.markdown()
        self.assertEqual(compact_table_framing(original, [table]), original)