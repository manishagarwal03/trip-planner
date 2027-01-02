"""Hosted session expiry and token renewal without consuming another turn."""
from unittest import TestCase
from test_hosted_ui import client, fixture


class HostedSessionRecoveryTests(TestCase):
    def test_saved_turn_renews_cookie_but_read_and_failure_do_not(self):
        _, _, cfg = fixture()
        c = client(cfg)
        self.assertFalse(c.get("/api/state").json()["session_active"])
        r = c.post("/api/chat", json={"message":"Bengaluru", "expected_session_active":False})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["session_active"])
        self.assertIn("Max-Age=86400", r.headers["set-cookie"])
        self.assertIn("HttpOnly", r.headers["set-cookie"])
        self.assertIn("Secure", r.headers["set-cookie"])
        self.assertNotIn("set-cookie", c.get("/api/state").headers)
        self.assertNotIn("set-cookie", c.post("/api/chat", json={"message":"fail"}).headers)

    def test_missing_previous_state_is_not_silently_recreated(self):
        redis, _, cfg = fixture(2)
        c = client(cfg)
        self.assertEqual(c.post("/api/chat", json={"message":"Bengaluru"}).status_code, 200)
        for key in list(redis.data):
            if key.endswith(":state"):
                del redis.data[key]
        r = c.post("/api/chat", json={"message":"Reduce to four days", "expected_session_active":True})
        self.assertEqual(r.status_code, 409, r.text)
        self.assertEqual(r.json()["code"], "session_expired")
        self.assertFalse(c.get("/api/state").json()["session_active"])
        # Rejected preflight did not consume the final turn.
        self.assertEqual(c.post("/api/chat", json={"message":"New trip", "expected_session_active":False}).status_code, 200)

    def test_token_mismatch_is_recoverable_without_weakening_auth(self):
        _, _, cfg = fixture(1)
        c = client(cfg)
        r = c.post("/api/chat", headers={"X-Trip-Session":"stale"}, json={"message":"Dubai"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["code"], "session_refresh_required")
        self.assertEqual(c.post("/api/chat", headers={"Origin":"https://evil.example"}, json={"message":"Dubai"}).status_code, 403)
        self.assertEqual(c.post("/api/chat", json={"message":"Dubai"}).status_code, 200)