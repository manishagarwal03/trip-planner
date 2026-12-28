"""Synthetic fixtures; no external calls."""
from datetime import date, timedelta
from decimal import Decimal
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from pydantic import ValidationError
from trip_planner.config.settings import Settings
from trip_planner.services.flight_search import (
    FlightSearchInput, FlightSearchError, search_flights, BASE_URL,
)


def params(**overrides):
    value = dict(origin="DXB", destination="TBS", departure_date=date.today() + timedelta(days=30),
                 adults=2, children=1, nonstop_only=True, max_journey_minutes=240)
    value.update(overrides)
    return FlightSearchInput(**value)


def fixture(p):
    legs, segments, itineraries = [], [], []
    for i, (duration, stops, price) in enumerate([(190, 0, "700"), (220, 0, "650"),
                                                   (300, 0, "400"), (230, 1, "300")]):
        ids = []
        directions = [(1, 2, p.departure_date)]
        if p.return_date:
            directions.append((2, 1, p.return_date))
        for j, (origin, dest, day) in enumerate(directions):
            lid = f"leg-{i}-{j}"
            sid = f"seg-{i}-{j}"
            ids.append(lid)
            departure, arrival = f"{day}T08:00:00", f"{day}T12:00:00"
            legs.append(dict(id=lid, origin_place_id=origin, destination_place_id=dest,
                             departure=departure, arrival=arrival, duration=duration,
                             stop_count=stops, segment_ids=[sid]))
            segments.append(dict(id=sid, origin_place_id=origin, destination_place_id=dest,
                                 marketing_carrier_id=10, marketing_flight_number="101", mode="flight"))
        itineraries.append(dict(id=f"opt-{i}", leg_ids=ids,
                                pricing_options=[dict(price=dict(amount=price))]))
    return dict(itineraries=itineraries, legs=legs, segments=segments,
                places=[dict(id=1, iata="DXB"), dict(id=2, iata="TBS")],
                carriers=[dict(id=10, name="Test Airline", iata="ZZ")])


class FlightSearchTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch("trip_planner.services.flight_search.get_settings").start()
        self.settings.return_value.get_api_key.return_value = "fake-key"
        self.opener = patch("trip_planner.services.flight_search.build_opener").start()
        self.addCleanup(patch.stopall)

    def response(self, payload):
        self.opener.return_value.open.return_value = io.BytesIO(json.dumps(payload).encode())

    def test_one_way_sorted_and_bounded(self):
        p = params(max_results=1)
        self.response(fixture(p))
        r = search_flights(p)
        self.assertEqual((r.received_count, r.filtered_count, r.matching_count, len(r.options)), (4, 2, 2, 1))
        self.assertEqual(r.options[0].reported_price, Decimal("650"))
        self.assertEqual(r.options[0].legs[0].flight_numbers, ["ZZ101"])
        self.assertNotIn("fake-key", r.model_dump_json())
        self.opener.return_value.open.assert_called_once()
        request = self.opener.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, f"{BASE_URL}/onewaytrip/fake-key/DXB/TBS/{p.departure_date}/2/1/0/Economy/AED")

    def test_round_trip_filters_return_too(self):
        p = params(return_date=date.today()+timedelta(days=34))
        data = fixture(p)
        data["legs"][1]["duration"] = 250
        self.response(data)
        r = search_flights(p)
        self.assertEqual(r.matching_count, 1)
        self.assertEqual(len(r.options[0].legs), 2)
        self.assertIn(f"/roundtrip/fake-key/DXB/TBS/{p.departure_date}/{p.return_date}/", self.opener.return_value.open.call_args.args[0].full_url)

    def test_no_match_distinct_from_empty(self):
        p = params(max_journey_minutes=1)
        self.response(fixture(p))
        self.assertEqual(search_flights(p).status, "no_matching_results")
        self.response({"itineraries": []})
        self.assertEqual(search_flights(p).status, "no_results")

    def test_bad_route_excluded(self):
        p = params()
        data = fixture(p)
        data["legs"][0]["departure"] = "1999-01-01T12:00:00"
        self.response(data)
        r = search_flights(p)
        self.assertEqual(r.invalid_count, 1)
        self.assertEqual(r.matching_count, 1)

    def test_missing_optional_place_references_disclosed(self):
        p = params()
        data = fixture(p)
        del data["places"]
        self.response(data)
        r = search_flights(p)
        self.assertIsNone(r.options[0].legs[0].origin_airport)
        self.assertTrue(any("not independently matched" in item for item in r.limitations))

    def test_invalid_responses_not_empty(self):
        for data in [{"error": "fake-key"}, {}, {"itineraries": [{}], "legs": [], "segments": []}]:
            self.response(data)
            with self.assertRaises(FlightSearchError) as e:
                search_flights(params())
            self.assertNotIn("fake-key", str(e.exception))

    def test_malformed_and_network_failure_sanitized_no_retry(self):
        for exc in [HTTPError(BASE_URL+"/fake-key", 429, "fake-key", {}, None), URLError("fake-key")]:
            self.opener.return_value.open.reset_mock()
            self.opener.return_value.open.side_effect = exc
            with self.assertRaises(FlightSearchError) as e:
                search_flights(params())
            self.assertNotIn("fake-key", str(e.exception))
            self.opener.return_value.open.assert_called_once()

    def test_invalid_input_and_missing_key_do_not_call_provider(self):
        for kwargs in [{"origin": "Dubai"}, {"destination": "DXB"}, {"departure_date": date.today()},
                       {"return_date": date.today()}, {"infants": 3}, {"max_results": 11}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                params(**kwargs)
        self.settings.return_value.get_api_key.side_effect = ValueError("secret")
        with self.assertRaisesRegex(FlightSearchError, "FLIGHTAPI_API_KEY"):
            search_flights(params())
        self.opener.assert_not_called()

    def test_diagnostics_reports_missing_mode_without_raw_values(self):
        p = params()
        data = fixture(p)
        for segment in data["segments"]:
            del segment["mode"]
            segment["secret-field"] = "fake-key"
            del segment["marketing_flight_number"]
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["rejection_counts"], {"segment_mode_missing_unidentified_flight": 4})
        self.assertEqual(diag["schema"]["segment_mode_counts"], {"missing": 4})
        self.assertNotIn("fake-key", json.dumps(diag))
        self.assertNotIn("secret-field", json.dumps(diag))
        self.opener.return_value.open.assert_called_once()

    def test_diagnostics_distinguishes_known_schema_errors(self):
        p = params()
        data = fixture(p)
        data["segments"][0]["mode"] = "FLIGHT"
        data["legs"][1]["duration"] = "fake-key"
        data["itineraries"][2]["leg_ids"] = ["fake-key"]
        data["itineraries"][3]["pricing_options"] = []
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["rejection_counts"], {
            "segment_mode_not_flight": 1, "leg_or_segment:validation:duration_minutes": 1,
            "leg_or_segment:missing:reference_or_unknown_field": 1,
            "missing_positive_price": 1,
        })
        self.assertNotIn("fake-key", json.dumps(diag))

    def test_diagnostics_on_success_preserves_filter_semantics(self):
        p = params()
        self.response(fixture(p))
        diag = {}
        result = search_flights(p, diagnostics=diag)
        self.assertEqual((diag["received_count"], diag["filtered_count"], diag["matching_count"]), (4, 2, 2))
        self.assertEqual(diag["rejection_counts"], {})
        self.assertEqual(result.status, "ok")

    def test_live_shape_without_mode_still_filters_and_ranks(self):
        p = params(max_results=1)
        data = fixture(p)
        for segment in data["segments"]:
            del segment["mode"]
            segment["operating_carrier_id"] = 10
        for place in data["places"]:
            place["type"] = "Airport"
            place["display_code"] = place.pop("iata")
        self.response(data)
        diag = {}
        r = search_flights(p, diagnostics=diag)
        self.assertEqual((r.received_count, r.invalid_count, r.filtered_count, r.matching_count),
                         (4, 0, 2, 2))
        self.assertEqual(r.options[0].reported_price, Decimal("650"))
        self.assertTrue(r.options[0].legs[0].flight_mode_inferred)
        self.assertEqual(r.options[0].legs[0].origin_airport, "DXB")
        self.assertEqual(r.options[0].legs[0].destination_airport, "TBS")
        self.assertEqual(diag["inferred_mode_count"], 4)
        self.assertTrue(any("Flight mode was inferred" in item for item in r.limitations))
        self.opener.return_value.open.assert_called_once()

    def test_missing_mode_without_matching_carrier_rejected(self):
        p = params()
        data = fixture(p)
        for segment in data["segments"]:
            del segment["mode"]
            segment["marketing_carrier_id"] = 999
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["rejection_counts"], {"segment_mode_missing_unidentified_flight": 4})

    def test_missing_mode_surface_place_and_explicit_nonflight_rejected(self):
        p = params()
        data = fixture(p)
        for segment in data["segments"]:
            del segment["mode"]
        data["segments"][0]["mode"] = "train"
        data["places"][0]["type"] = "train_station"
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["rejection_counts"], {"segment_mode_not_flight": 1, "segment_surface_transport_place": 3})

    def test_missing_mode_roundtrip_still_checks_return_duration(self):
        p = params(return_date=date.today()+timedelta(days=34))
        data = fixture(p)
        for segment in data["segments"]:
            del segment["mode"]
        data["legs"][1]["duration"] = 250
        self.response(data)
        r = search_flights(p)
        self.assertEqual(r.matching_count, 1)
        self.assertEqual(len(r.options[0].legs), 2)
        self.assertTrue(all(leg.flight_mode_inferred for leg in r.options[0].legs))

    def test_roundtrip_duplicate_reference_records_are_consolidated(self):
        p = params(return_date=date.today()+timedelta(days=34))
        data = fixture(p)
        for name in ("legs", "segments", "places", "carriers"):
            # Exact and irrelevant-metadata differences must not reject the response.
            data[name].append(dict(data[name][0], unused_metadata="ignored"))
        for carrier in data["carriers"]:
            carrier["display_code"] = carrier.pop("iata")
        self.response(data)
        diag = {}
        r = search_flights(p, diagnostics=diag)
        self.assertEqual((r.received_count, r.invalid_count, r.filtered_count, r.matching_count), (4, 0, 2, 2))
        self.assertEqual(len(r.options[0].legs), 2)
        self.assertEqual(r.options[0].legs[0].flight_numbers, ["ZZ101"])
        for name in ("legs", "segments", "places", "carriers"):
            self.assertEqual(diag["reference_indexes"][name]["equivalent_duplicate_count"], 1)
        self.assertTrue(any("duplicate provider references" in item for item in r.limitations))
        self.opener.return_value.open.assert_called_once()

    def test_conflicting_leg_stays_quarantined_even_if_repeated_again(self):
        p = params()
        data = fixture(p)
        original = data["legs"][0]
        data["legs"].extend([dict(original, duration=999), dict(original)])
        self.response(data)
        diag = {}
        r = search_flights(p, diagnostics=diag)
        self.assertEqual(r.invalid_count, 1)
        self.assertEqual(r.matching_count, 1)
        self.assertEqual(diag["rejection_counts"], {"conflicting_leg_reference": 1})
        self.assertEqual(diag["reference_indexes"]["legs"]["conflicting_id_count"], 1)

    def test_conflicting_airport_must_not_be_treated_as_missing_optional_reference(self):
        p = params()
        data = fixture(p)
        data["places"].append(dict(data["places"][0], iata="XXX"))
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["rejection_counts"], {"conflicting_place_reference": 4})

    def test_bad_index_identifies_exact_collection(self):
        p = params()
        data = fixture(p)
        data["segments"] = {}
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["response_error"], "segments_not_a_list")
        self.assertIn("legs", diag["reference_indexes"])

    def test_carrier_conflict_blocks_affected_itineraries_even_with_explicit_mode(self):
        p = params()
        data = fixture(p)
        data["carriers"].append(dict(data["carriers"][0], name="Other Airline"))
        self.response(data)
        diag = {}
        with self.assertRaises(FlightSearchError):
            search_flights(p, diagnostics=diag)
        self.assertEqual(diag["rejection_counts"], {"conflicting_carrier_reference": 4})

    def test_settings_key_masked(self):
        s = Settings(flightapi_api_key="fixture-secret", _env_file=None)
        self.assertEqual(s.get_api_key("flightapi"), "fixture-secret")
        self.assertNotIn("fixture-secret", repr(s))


if __name__ == "__main__":
    unittest.main()
