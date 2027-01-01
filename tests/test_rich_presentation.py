"""Deterministic visual metadata and link regressions: no provider calls."""
from datetime import date
from importlib.util import find_spec
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import json
import os
from pathlib import Path
import shutil
import unittest

from trip_planner.models.conversation import Capability, ConversationState, TripContext
from trip_planner.models.discovery import DiscoveryOption, DiscoveryReport
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryDay, ItineraryReport
from trip_planner.models.budget import TripCostItem
from trip_planner.models.presentation import AdvisorPresentation, PresentationTable
from trip_planner.models.research import ResearchEvidence
from trip_planner.services.advisor_presentation import project_tables
from trip_planner.services.budget import normalize_itinerary_costs
from trip_planner.services.conversation_presentation import SourceFootnotes, compact_discovery, compact_report
from trip_planner.services.contextual_followup import selected_hotel_reply
from trip_planner.services.response_synthesis import report_anchors, safe_request, strip_citations
from trip_planner.services.rich_presentation import cost_chart, enrich_presentation, safe_related_url
from scripts.routing_diagnostics import safe_routing
from trip_planner.evaluation.runner import safe_routing as evaluation_routing


def evidence(eid, url, kind="search"):
    return ResearchEvidence(evidence_id=eid, stage="chat_hotel", scope="hotel",
        kind=kind, provider="test", retrieved_at="2027-01-02", url=url)


def ctx():
    return TripContext(origin="Bengaluru", destination="Chikmagalur",
        duration_days=4, start_date=date(2027,2,15), return_date=date(2027,2,18),
        constraints={"total_budget":{"amount":"45000","currency":"INR"}},
        travellers={"adults":2,"children_count":1,"children_ages":[9]},
        preferences={"dietary_preferences":["vegetarian"]})


def hotels():
    return HotelResearchReport(hotels=[
        HotelOption(name="Estate A", location="Chikmagalur, India",
            rationale="Quiet plantation setting and gardens.", family_friendly=True,
            parking_available=True, vegetarian_breakfast=None,
            evidence_ids=["a"], limitations=["Breakfast inclusion remains unverified."]),
        HotelOption(name="Estate B", location="Chikmagalur, India",
            rationale="Mountain views and a nature walk.", family_friendly=None,
            parking_available=False, vegetarian_breakfast=True, evidence_ids=["b"]),
    ])


def render_hotel():
    notes=SourceFootnotes()
    notes.add_evidence([evidence("a","https://example.org/estate-a"), evidence("b","https://example.com/estate-b"),
                        evidence("unused","https://example.net/not-cited")])
    report=hotels()
    draft=compact_report(Capability.HOTEL,report,notes,context=ctx(),message="Compare family hotels with parking")
    labels,_=report_anchors(report)
    answer,meta=project_tables(draft,labels)
    return answer,meta,notes


def render_plan():
    report=ItineraryReport(days=[
        ItineraryDay(day=1,title="Arrival",activities=["Drive to stay","Garden walk"],transport_notes="Allow about 5 hours."),
        ItineraryDay(day=2,title="Wildlife",activities=["Morning safari"],considerations=["Confirm safari permits."]),
        ItineraryDay(day=3,title="Rest",activities=["Coffee estate visit"]),
        ItineraryDay(day=4,title="Return",activities=["Drive home"]),
    ],cost_items=[TripCostItem(category=k,minimum={"currency":"INR","amount":lo},
            maximum={"currency":"INR","amount":hi},assumption="Whole party, estimates only.")
        for k,lo,hi in [("transport",5000,6500),("accommodation",18000,21000),("meals",6000,9000),("activities",3000,4500)]])
    report=normalize_itinerary_costs(report,ctx())
    notes=SourceFootnotes()
    labels,_=report_anchors(report)
    answer,meta=project_tables(compact_report(Capability.ITINERARY,report,notes,context=ctx()),labels)
    return answer,meta,notes


class RichPresentationTests(unittest.TestCase):
    def test_links_bound_to_own_place_and_evidence_only(self):
        answer,meta,notes=render_hotel()
        rich=enrich_presentation(meta,answer,notes)
        self.assertEqual(rich.tables,meta.tables)
        self.assertEqual([(g.row_index,g.label) for g in rich.place_actions],[(0,"Estate A"),(1,"Estate B")])
        for g,suffix in zip(rich.place_actions,["estate-a","estate-b"]):
            links={l.kind:l.url for l in g.links}
            self.assertTrue(links["related_page"].endswith(suffix))
            search=parse_qs(urlsplit(links["map_search"]).query)
            route=parse_qs(urlsplit(links["directions"]).query)
            self.assertEqual(search,{"api":["1"],"query":[g.label+", Chikmagalur, India"]})
            self.assertEqual(route,{"api":["1"],"destination":[g.label+", Chikmagalur, India"]})
            self.assertNotIn("Bengaluru",links["directions"])
        self.assertNotIn("not-cited",rich.model_dump_json())
        self.assertNotIn("unused",rich.model_dump_json())

    def test_discovery_maps_are_name_searches_not_verified_points(self):
        notes=SourceFootnotes()
        report=DiscoveryReport(candidates=[
            DiscoveryOption(city_or_region="Kabini",country="India",rationale="Wildlife."),
            DiscoveryOption(city_or_region="Coorg",country="India",rationale="Coffee.")])
        draft=compact_discovery(report,ctx(),notes)
        answer,meta=project_tables(draft,report_anchors(report)[0])
        rich=enrich_presentation(meta,answer,notes)
        self.assertEqual(len(rich.place_actions),2)
        self.assertTrue(all(len(g.links)==2 for g in rich.place_actions))
        self.assertIn("Kabini%2C+India",rich.place_actions[0].links[0].url)

    def test_single_pick_not_expanded(self):
        notes=SourceFootnotes()
        notes.add_evidence([evidence("a","https://example.org/a")])
        reply=strip_citations(selected_hotel_reply(hotels().hotels[0],ctx(),notes))
        rich=enrich_presentation(None,reply,notes)
        self.assertEqual(rich.tables,[])
        self.assertEqual(len(rich.place_actions),1)
        self.assertEqual(rich.place_actions[0].label,"Estate A")
        self.assertIsNone(rich.place_actions[0].table_index)
        self.assertNotIn("Estate B",rich.model_dump_json())
        self.assertIsNone(enrich_presentation(None,"Unable to select a hotel.",notes))

    def test_source_links_are_conservative(self):
        for url in ["http://example.org/a","javascript:alert(1)","https://user:pw@example.com",
                    "https://127.0.0.1/a","https://example.org:123/a","https://x.local",
                    "https://example.org/?api_key=secret","https://example.org/#token=secret",
                    "https://example.org/ bad","https://example.org\\@evil.test"]:
            with self.subTest(url=url):
                self.assertFalse(safe_related_url(url))
        self.assertTrue(safe_related_url("https://example.org/stay?lang=en"))
        notes=SourceFootnotes()
        notes.add_evidence([evidence("a","https://example.com/secret?token=secret"),
                            evidence("b","https://example.com/provider",kind="maps")])
        report=hotels()
        draft=compact_report(Capability.HOTEL,report,notes,context=ctx())
        answer,meta=project_tables(draft,report_anchors(report)[0])
        rich=enrich_presentation(meta,answer,notes)
        self.assertTrue(all(l.kind!="related_page" for g in rich.place_actions for l in g.links))

    def test_conflicting_and_unbound_places_fail_closed(self):
        answer,meta,notes=render_hotel()
        notes.associate_place("hotels","Estate A","Different location",["b"])
        rich=enrich_presentation(meta,answer,notes)
        self.assertEqual([g.label for g in rich.place_actions],["Estate B"])
        # An intact table is required, independent of metadata.
        self.assertEqual(enrich_presentation(meta,answer.replace("Estate A","Elsewhere"),notes),meta)

    def test_chart_exact_ranges_keeps_complete_plan(self):
        answer,meta,notes=render_plan()
        rich=enrich_presentation(meta,answer,notes)
        self.assertEqual([t.kind for t in rich.tables],["itinerary","costs"])
        chart=rich.cost_charts[0]
        self.assertEqual(chart.table_index,1)
        self.assertEqual(chart.currency,"INR")
        self.assertEqual([(int(b.minimum),int(b.maximum)) for b in chart.bars],
            [(5000,6500),(18000,21000),(6000,9000),(3000,4500)])
        self.assertIn("No separate contingency",answer)
        self.assertIn("Estimated total",answer)
        self.assertEqual(rich.place_actions,[]) # day headings are not locations
        self.assertEqual(json.loads(rich.model_dump_json())["cost_charts"][0]["bars"][0]["maximum"],"6500")

    def test_chart_unsupported_ranges_fallback(self):
        base=[["Transport","INR 5 (illustrative whole-party estimate). Fuel"],
              ["Meals","INR 10–INR 20 (illustrative whole-party estimate). Food"]]
        def chart(rows):
            return cost_chart(PresentationTable(kind="costs",columns=["Category","Estimate"],rows=rows),0)
        self.assertIsNotNone(chart(base))
        for bad in ["AED 10 (illustrative whole-party estimate). Food",
                    "INR 20–INR 10 (illustrative whole-party estimate). Food",
                    "INR 10–AED 20 (illustrative whole-party estimate). Food",
                    "INR 15 or 20 (illustrative whole-party estimate). Food",
                    "INR NaN (illustrative whole-party estimate). Food",
                    "INR 10000000000000 (illustrative whole-party estimate). Food"]:
            self.assertIsNone(chart([base[0],["Meals",bad]]))
        self.assertIsNone(chart([base[0],base[0]]))

    def test_links_and_charts_never_enter_synthesis_payload(self):
        answer,meta,notes=render_hotel()
        rich=enrich_presentation(meta,answer,notes)
        request=safe_request(ConversationState(context=ctx()),"Compare both hotels",answer,fixed_tables=rich.tables)
        payload=request.payload()
        self.assertNotIn("https://",payload)
        self.assertNotIn("place_actions",payload)
        self.assertNotIn("cost_charts",payload)
        self.assertIn("[[TABLE_1]]",payload)

    def test_only_bounded_counts_in_diagnostics(self):
        original={"presentation_link_groups":2,"presentation_chart_count":1,"place_actions":[{"private":"url"}]}
        for fn in (safe_routing,evaluation_routing):
            self.assertEqual(fn(original),{"presentation_link_groups":2,"presentation_chart_count":1})
            self.assertNotIn("presentation_link_groups",fn({"presentation_link_groups":100}))


@unittest.skipUnless(find_spec("crewai"),"CrewAI not installed")
class RichFlowGateTests(unittest.TestCase):
    def test_rich_metadata_added_after_single_existing_synthesis(self):
        from trip_planner.flows.conversation import ConversationFlow
        notes=SourceFootnotes()
        notes.add_evidence([evidence("a","https://example.org/a")])
        report=hotels()
        text=compact_report(Capability.HOTEL,report,notes,context=ctx())
        calls=[]
        def synthesize(request):
            calls.append(request.payload())
            return None, {"stage":"chat_synthesis","synthesis_status":"fallback","synthesis_attempts":1}
        state=SimpleNamespace(conversation=ConversationState(context=ctx()),message="Compare hotels",
                              actions=[Capability.HOTEL],metrics=[],routing={},sources=[])
        flow=SimpleNamespace(state=state,_presentation=None,_runtime=SimpleNamespace(synthesize=synthesize))
        reply=ConversationFlow._present_research(flow,text,notes,labels=report_anchors(report)[0])
        self.assertEqual(len(calls),1)
        self.assertNotIn("https://",calls[0])
        self.assertIn("| Stay |",reply)
        self.assertEqual(len(flow._presentation.place_actions),2)
        self.assertEqual(state.routing["presentation_link_groups"],2)

    def test_restricted_and_incomplete_turns_have_no_rich_metadata(self):
        from trip_planner.flows.conversation import ConversationFlow
        answer,_,notes=render_hotel()
        for metric in [{"agent_live_calls":{"places":1}},{"research_contract_status":"incomplete"}]:
            state=SimpleNamespace(conversation=ConversationState(context=ctx()),message="Compare hotels",
                                  actions=[Capability.HOTEL],metrics=[metric],routing={},sources=[])
            flow=SimpleNamespace(state=state,_presentation=None,_runtime=SimpleNamespace())
            ConversationFlow._present_research(flow,answer,notes,labels=["Estate A","Estate B"])
            self.assertIsNone(flow._presentation)
            self.assertNotIn("presentation_link_groups",state.routing)


@unittest.skipUnless(find_spec("playwright"),"Optional Playwright unavailable")
class BrowserPresentationTests(unittest.TestCase):
    """Actual browser, synthetic API fixtures, strict CSP; no network calls."""
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        cls.playwright=sync_playwright().start()
        binary=os.getenv("TRIP_TEST_CHROMIUM") or shutil.which("chromium")
        if not binary and not Path(cls.playwright.chromium.executable_path).is_file():
            cls.playwright.stop()
            raise unittest.SkipTest("Optional Chromium browser unavailable")
        try:
            cls.browser=cls.playwright.chromium.launch(headless=True,
                executable_path=binary, args=["--disable-dev-shm-usage"])
        except Exception:
            cls.playwright.stop()
            raise unittest.SkipTest("Optional Chromium could not launch")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def fixture(self, width, height, answer, presentation):
        static=Path(__file__).resolve().parents[1]/"trip_planner"/"ui"/"static"
        context=self.browser.new_context(viewport={"width":width,"height":height})
        self.addCleanup(context.close)
        page=context.new_page()
        external=[]
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        state={"context":{},"pending":[],"budget":{},"models":{}}
        def route(r):
            url=urlsplit(r.request.url)
            if url.hostname!="127.0.0.1" or url.port!=8765:
                external.append(r.request.url)
                return r.abort()
            if url.path in {"/","/app.js","/app.css"}:
                filename={"/":"index.html","/app.js":"app.js","/app.css":"app.css"}[url.path]
                headers={"Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'",
                         "Referrer-Policy":"no-referrer"}
                return r.fulfill(status=200,body=(static/filename).read_text(),headers=headers,
                    content_type={"/":"text/html","/app.js":"text/javascript","/app.css":"text/css"}[url.path])
            if url.path=="/api/state":
                return r.fulfill(json=state)
            if url.path=="/api/chat":
                result={**state,"reply":answer,"presentation":presentation,"sources":[],"actions":["hotel"],
                    "metrics":[{"stage":"turn","elapsed_seconds":0.1}],"routing":{}}
                return r.fulfill(json=result)
            return r.fulfill(status=404,body="")
        page.route("**/*",route)
        page.goto("http://127.0.0.1:8765/")
        page.locator("#message").fill("Synthetic visual test")
        page.locator("#send").click()
        page.locator(".turn.assistant").wait_for()
        self.assertFalse(errors)
        self.assertFalse(external)
        return page,external,errors

    def test_desktop_cards_toggle_and_safe_links(self):
        answer,meta,notes=render_hotel()
        rich=enrich_presentation(meta,answer,notes).model_dump(mode="json")
        page,external,errors=self.fixture(1280,900,answer,rich)
        self.assertEqual(page.locator(".travel-card").count(),2)
        self.assertIn("Breakfast inclusion remains unverified.",page.locator(".travel-card").first.inner_text())
        self.assertEqual(page.locator(".place-link").count(),6)
        self.assertTrue(page.locator(".table-wrap").is_hidden())
        self.assertEqual(page.locator(".place-link").first.get_attribute("rel"),"noopener noreferrer")
        page.locator(".visual-toggle").click()
        self.assertTrue(page.locator(".table-wrap").is_visible())
        self.assertTrue(page.locator(".travel-cards").is_hidden())
        page.locator(".visual-toggle").click()
        self.assertTrue(page.locator(".travel-cards").is_visible())
        self.assertFalse(external)
        self.assertFalse(errors)
        screenshot=os.getenv("TRIP_TEST_SCREENSHOTS")
        if screenshot:
            page.screenshot(path=str(Path(screenshot)/"phase5e4-hotel-desktop.png"))

    def test_mobile_timeline_chart_and_table_fallback(self):
        answer,meta,notes=render_plan()
        rich=enrich_presentation(meta,answer,notes).model_dump(mode="json")
        page,external,errors=self.fixture(390,844,answer,rich)
        self.assertEqual(page.locator(".timeline-day").count(),4)
        self.assertEqual(page.locator(".cost-meter").count(),4)
        self.assertIn("not a total",page.locator(".cost-visual .visual-note").inner_text())
        self.assertIn("No separate contingency",page.locator(".turn.assistant .bubble").inner_text())
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"),390)
        screenshot=os.getenv("TRIP_TEST_SCREENSHOTS")
        if screenshot:
            page.locator(".cost-visual").scroll_into_view_if_needed()
            page.screenshot(path=str(Path(screenshot)/"phase5e4-mobile-cost.png"))
        self.assertFalse(external)
        self.assertFalse(errors)

    def test_tampered_metadata_fallback_and_unsafe_links(self):
        answer,meta,notes=render_hotel()
        rich=enrich_presentation(meta,answer,notes).model_dump(mode="json")
        rich["tables"][0]["rows"][0][0]="Wrong hotel"
        page,_,_=self.fixture(1100,820,answer,rich)
        self.assertEqual(page.locator(".travel-card").count(),0)
        self.assertTrue(page.locator(".table-wrap").is_visible())
        rich=enrich_presentation(meta,answer,notes).model_dump(mode="json")
        rich["place_actions"][0]["links"][0]["url"]="javascript:alert(1)"
        page,external,errors=self.fixture(1100,820,answer,rich)
        self.assertEqual(page.locator(".place-link").count(),5)
        self.assertFalse(external)
        self.assertFalse(errors)


if __name__=="__main__":
    unittest.main()