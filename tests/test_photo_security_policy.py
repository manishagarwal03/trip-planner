"""Allow only the explicitly selected photo service, retaining other CSP protections."""
from unittest import TestCase
from fastapi.testclient import TestClient
from test_hosted_ui import FakeChat, client, fixture
from trip_planner.ui.api import create_app


class PhotoSecurityPolicyTests(TestCase):
    def assert_policy(self, response):
        self.assertEqual(response.status_code, 200)
        csp = dict((part.strip().split(" ", 1)) for part in response.headers["content-security-policy"].split(";") if part.strip())
        self.assertEqual(csp["img-src"], "'self' https://upload.wikimedia.org")
        self.assertEqual(csp["connect-src"], "'self' https://commons.wikimedia.org")
        for key in ("default-src", "script-src", "style-src", "form-action"):
            self.assertEqual(csp[key], "'self'")
        for key in ("frame-ancestors", "base-uri", "object-src"):
            self.assertEqual(csp[key], "'none'")
        self.assertEqual(response.headers["referrer-policy"], "no-referrer")

    def test_hosted_policy(self):
        _, _, cfg = fixture()
        self.assert_policy(client(cfg).get("/"))

    def test_local_policy(self):
        self.assert_policy(TestClient(create_app(FakeChat()), base_url="http://localhost:8765").get("/"))
