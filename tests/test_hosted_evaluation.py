"""Offline hosted recording, opt-in, isolation, redaction and export tests."""
from dataclasses import replace
import json

from test_hosted_ui import fixture, client, FakeRedis, FakeChat
from trip_planner.ui.hosted_evaluation import EvaluationStore, PREFIX
from trip_planner.ui.hosted import create_hosted_app
from scripts.export_hosted_evaluations import export
from fastapi.testclient import TestClient


class EvaluationRedis(FakeRedis):
    def __init__(self):
        super().__init__()
        self.expiry = {}
        self.fail_archive = False

    def call(self, cmd, *args):
        if cmd == "SET" and isinstance(args[0], str) and args[0].startswith(PREFIX):
            if self.fail_archive:
                from trip_planner.ui.hosted_store import StoreError
                raise StoreError("mock private detail")
            self.expiry[args[0]] = args[-1]
        if cmd == "SCAN":
            return ["0", [key for key in self.data if key.startswith(PREFIX+"turn:")]]
        if cmd == "TTL":
            return self.expiry.get(args[0], -2)
        return super().call(cmd, *args)


class EvalChat(FakeChat):
    def ask(self, message):
        result = super().ask(message)
        result.metrics = [{"stage": "understand_turn", "token_usage": {"total_tokens": 42}},
                          {"stage": "turn", "elapsed_seconds": 0.1}]
        result.routing = {"execution_type": "direct_reply"}
        if message == "research":
            result.routing["specialist_live_lookup"] = True
        return result


def setup(research=True):
    _, store, cfg = fixture()
    redis = EvaluationRedis()
    store.redis = redis
    e = EvaluationStore(redis, cfg.key, 72)
    cfg = replace(cfg, evaluation=e, evaluation_testers=frozenset({"a", "b"}),
                  evaluation_research_allowed=research)
    return redis, e, cfg


def use_eval_chat(c, cfg):
    return TestClient(create_hosted_app(cfg, EvalChat), base_url=cfg.origin,
                      cookies=c.cookies, headers=dict(c.headers))


def test_explicit_consent_is_per_turn_and_export(tmp_path):
    redis, e, cfg = setup()
    a = use_eval_chat(client(cfg), cfg)
    assert 'id="evaluation-consent"' in a.get("/").text
    assert a.post("/api/chat", json={"message": "Bengaluru"}).status_code == 200
    assert e.export_rows() == []
    reply = a.post("/api/chat", json={"message": "Mysuru", "record_evaluation": True})
    assert reply.status_code == 200
    rid = reply.json()["evaluation"]["record_id"]
    assert redis.expiry[PREFIX+"turn:"+rid] == 72*3600
    row = e.export_rows()[0]
    assert row["state_before"]["context"]["origin"] == "Bengaluru"
    assert row["state_after"]["context"]["origin"] == "Mysuru"
    assert row["reply"] == "Mysuru"
    assert row["metrics"][0]["token_usage"]["total_tokens"] == 42
    assert "Mysuru" not in redis.data[PREFIX+"turn:"+rid]
    assert a.post("/api/chat", json={"message": "Coorg", "record_evaluation": False}).status_code == 200
    assert len(e.export_rows()) == 1
    assert a.post("/api/reset", json={}).status_code == 200
    assert len(e.export_rows()) == 1
    path, summary = export(e, tmp_path)
    assert summary["turns"] == 1
    assert summary["reported_token_usage"]["total_tokens"] == 42
    assert json.loads((path/"turns"/"turn_0001.json").read_text())["reply"] == "Mysuru"


def test_feedback_isolation_and_denial():
    redis, e, cfg = setup()
    a = use_eval_chat(client(cfg), cfg)
    b = use_eval_chat(client(cfg, "b", "two"), cfg)
    rid = a.post("/api/chat", json={"message": "Dubai", "record_evaluation": True}).json()["evaluation"]["record_id"]
    payload = {"record_id": rid, "rating": "needs_improvement"}
    assert b.post("/api/evaluation/feedback", json=payload).status_code == 404
    assert a.post("/api/evaluation/feedback", json=payload).status_code == 200
    assert a.post("/api/evaluation/feedback", json=payload).status_code == 404
    assert e.export_rows()[0]["feedback"]["rating"] == "needs_improvement"
    assert redis.expiry[PREFIX+"feedback:"+rid] <= redis.expiry[PREFIX+"turn:"+rid]
    restricted = replace(cfg, evaluation_testers=frozenset({"a"}))
    c = client(restricted, "b", "two")
    assert 'id="evaluation-consent"' not in c.get("/").text
    assert c.post("/api/chat", json={"message": "test", "record_evaluation": True}).status_code == 403


def test_uncertain_is_sticky_reset_and_failed_turn_safe():
    _, e, cfg = setup()
    a = use_eval_chat(client(cfg), cfg)
    a.post("/api/chat", json={"message": "research"})
    a.post("/api/chat", json={"message": "Coorg", "record_evaluation": True})
    row = e.export_rows()[0]
    assert row["reply"] is None and row["report_content_mode"] == "metadata_only"
    a.post("/api/reset", json={})
    a.post("/api/chat", json={"message": "passport number 123456789", "record_evaluation": True})
    row = e.export_rows()[-1]
    assert "123456789" not in json.dumps(row)
    assert row["reply_redacted"]
    assert a.post("/api/chat", json={"message": "fail", "record_evaluation": True}).status_code == 502
    row = e.export_rows()[-1]
    assert row["status"] == "failed" and row["reply"] is None
    assert "secret provider detail" not in json.dumps(row)
    assert "not committed" not in json.dumps(row)


def test_archive_failure_does_not_fail_chat():
    redis, e, cfg = setup()
    a = use_eval_chat(client(cfg), cfg)
    redis.fail_archive = True
    result = a.post("/api/chat", json={"message": "Delhi", "record_evaluation": True})
    assert result.status_code == 200
    assert result.json()["evaluation"]["status"] == "unavailable"
    assert a.get("/api/state").json()["context"]["origin"] == "Delhi"
    assert e.export_rows() == []


def test_generated_reports_are_permission_gated_and_links_removed():
    from trip_planner.models.hotel import HotelResearchReport, HotelOption
    from trip_planner.models.conversation import Capability
    class HotelChat(EvalChat):
        def ask(self, message):
            result = super().ask(message)
            self.state.reports["hotel"] = HotelResearchReport(hotels=[HotelOption(
                name="Example Hotel", location="Mysuru", rationale="Family-friendly",
                limitations=["See https://example.com/source"])])
            result.actions = [Capability.HOTEL]
            result.reply = "Example Hotel. See https://example.com/source"
            result.sources = [{"url": "https://example.com/source"}]
            result.routing = {"execution_type": "specialist"}
            result.metrics.insert(1, {"stage": "chat_hotel", "tool_calls": {"search": 1}})
            return result
    for allowed in (False, True):
        _, e, cfg = setup(research=allowed)
        c = client(cfg)
        a = TestClient(create_hosted_app(cfg, HotelChat), base_url=cfg.origin,
                       cookies=c.cookies, headers=dict(c.headers))
        assert a.post("/api/chat", json={"message": "Hotels", "record_evaluation": True}).status_code == 200
        row = e.export_rows()[0]
        report = row["state_after"]["reports"]["hotel"]
        assert row["reply_recorded"] is allowed
        assert ("generated_content" in report) is allowed
        assert report["type"] == "HotelResearchReport"
        assert "https://example.com" not in json.dumps(row)
        assert row["supporting_source_count"] == 1


def test_legacy_state_requires_new_trip_for_full_capture():
    _, e, cfg = setup()
    a = client(replace(cfg, evaluation=None))
    assert a.post("/api/chat", json={"message": "Dubai"}).status_code == 200
    a = use_eval_chat(a, cfg)
    a.post("/api/chat", json={"message": "Coorg", "record_evaluation": True})
    assert e.export_rows()[-1]["reply"] is None
    a.post("/api/reset", json={})
    a.post("/api/chat", json={"message": "Mysuru", "record_evaluation": True})
    assert e.export_rows()[-1]["reply"] == "Mysuru"