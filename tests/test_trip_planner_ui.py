"""Local HTTP integration with a fake conversation; never invokes live APIs."""
from unittest import TestCase, skipUnless
from importlib.util import find_spec
from types import SimpleNamespace
import re

from trip_planner.models.conversation import ConversationState, TurnResult
from trip_planner.services.direct_lookup import DirectLookupSession

@skipUnless(find_spec("fastapi") and find_spec("httpx"), "Install UI extra and httpx")
class UITests(TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from trip_planner.ui.api import create_app
        class Fake:
            def __init__(self):
                self.state=ConversationState()
                self.direct_lookups=DirectLookupSession(flight_limit=1,maps_limit=2)
                self.messages=[]
            def ask(self,message):
                self.messages.append(message)
                self.state.context.origin="Bengaluru"
                self.state.context.origin_country="India"
                self.state.context.party_size=3
                self.direct_lookups.reserve("flights")
                return TurnResult(reply="**Fixture reply**",actions=["discovery"],
                    metrics=[{"stage":"turn","elapsed_seconds":1.0,"private_payload":"secret"}],
                    routing={"execution_type":"specialist","private_payload":"secret"})
            def reset(self):
                self.state=ConversationState()
        self.chat=Fake()
        self.client=TestClient(create_app(self.chat), base_url="http://127.0.0.1:8765")
        page=self.client.get("/")
        self.assertEqual(page.status_code,200)
        token=re.search(r'name="trip-session" content="([^"]+)"',page.text)[1]
        self.headers={"x-trip-session":token}

    def test_chat_state_and_reset_preserve_budget(self):
        response=self.client.post("/api/chat",headers=self.headers,json={"message":"A trip"})
        self.assertEqual(response.status_code,200)
        data=response.json()
        self.assertEqual(data["reply"],"**Fixture reply**")
        self.assertEqual(data["context"]["origin_country"],"India")
        self.assertEqual(data["context"]["party_size"],3)
        self.assertNotIn("private_payload",str(data))
        self.assertEqual(data["budget"]["calls"]["flights"],1)
        state=self.client.get("/api/state",headers=self.headers).json()
        self.assertNotIn("reply",state)
        self.assertNotIn("history",str(state))
        reset=self.client.post("/api/reset",headers=self.headers,json={}).json()
        self.assertNotIn("origin",reset["context"])
        self.assertEqual(reset["budget"]["calls"]["flights"],1)

    def test_local_guards_and_bad_input(self):
        self.assertEqual(self.client.get("/api/state").status_code,403)
        self.assertEqual(self.client.get("/api/state",headers={**self.headers,"host":"example.com"}).status_code,403)
        self.assertEqual(self.client.post("/api/chat",headers={**self.headers,"origin":"https://example.com"},
                        json={"message":"hello"}).status_code,403)
        for message,code in [("",422),("   ",422),("/flights a b",400),("x"*6001,422)]:
            response=self.client.post("/api/chat",headers=self.headers,json={"message":message})
            self.assertEqual(response.status_code,code)
            self.assertNotIn("x"*40,response.text)
        self.assertFalse(self.chat.messages)
        self.assertIn("no-store",self.client.get("/").headers["cache-control"])

    def test_failure_sanitized(self):
        def fail(_): raise RuntimeError("PRIVATE_PROVIDER_PAYLOAD")
        self.chat.ask=fail
        response=self.client.post("/api/chat",headers=self.headers,json={"message":"hello"})
        self.assertEqual(response.status_code,502)
        self.assertNotIn("PRIVATE_PROVIDER_PAYLOAD",response.text)