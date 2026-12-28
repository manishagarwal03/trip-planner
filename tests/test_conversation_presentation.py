import unittest
from trip_planner.services.conversation import render_direct_reply

class DirectReplyTests(unittest.TestCase):
    def test_no_duplicate_question(self):
        question = "Do you have any specific places in mind?"
        self.assertEqual(render_direct_reply("Great! " + question, question), "Great! " + question)

    def test_keep_distinct_question(self):
        self.assertEqual(render_direct_reply("Noted.", "Which country?"), "Noted.\n\nWhich country?")

    def test_pending_clarification(self):
        self.assertEqual(render_direct_reply("", "What passport nationality?"), "What passport nationality?")
