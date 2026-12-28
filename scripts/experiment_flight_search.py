"""One direct flight search; no LLM, agent loop, booking or persistence."""
import argparse
import json
from time import perf_counter
from trip_planner.services.flight_search import FlightSearchInput, FlightSearchError, search_flights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("origin", "destination", "departure-date"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--return-date")
    parser.add_argument("--adults", type=int, default=1)
    parser.add_argument("--children", type=int, default=0)
    parser.add_argument("--infants", type=int, default=0)
    parser.add_argument("--cabin-class", default="Economy")
    parser.add_argument("--currency", default="AED")
    parser.add_argument("--nonstop-only", action="store_true")
    parser.add_argument("--max-journey-minutes", type=int)
    parser.add_argument("--max-results", type=int, default=3)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Print safe schema field types and rejection counts, never raw provider payload.")
    args = vars(parser.parse_args())
    metrics_only = args.pop("metrics_only")
    diagnostics = {} if args.pop("diagnostics") else None
    try:
        params = FlightSearchInput(**args)
    except ValueError:
        parser.error("Invalid airports, dates, travellers or search limits.")
    start = perf_counter()
    try:
        result = search_flights(params, diagnostics=diagnostics)
    except FlightSearchError as exc:
        print(json.dumps({"status": "error", "error": str(exc),
                          "elapsed_seconds": round(perf_counter() - start, 3)}))
        if diagnostics is not None:
            print(json.dumps({"diagnostics": diagnostics}, indent=2))
        return 1
    elapsed = round(perf_counter() - start, 3)
    if not metrics_only:
        print(result.model_dump_json(indent=2))
    print(json.dumps({"status": result.status, "received_count": result.received_count,
                      "invalid_count": result.invalid_count, "filtered_count": result.filtered_count,
                      "matching_count": result.matching_count, "returned_count": len(result.options),
                      "elapsed_seconds": elapsed, "provider_requests": 1}))
    if diagnostics is not None:
        print(json.dumps({"diagnostics": diagnostics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
