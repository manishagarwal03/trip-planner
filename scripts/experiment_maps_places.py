"""Direct, single-request Maps Experience smoke test; no LLM or artifact storage."""
import argparse
import json
from time import perf_counter

from trip_planner.services.maps_places import MapsPlacesInput
from trip_planner.tools.maps_places import MapsPlacesTool

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--max-results", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--metrics-only", action="store_true",
                        help="Do not display provider content; print status, count and time only.")
    args = parser.parse_args()
    try:
        params = MapsPlacesInput(query=args.query, max_results=args.max_results)
    except ValueError:
        parser.error("Supply a public place query, 3–400 characters, and 1–5 results.")
    tool = MapsPlacesTool(max_usage_count=1)
    start = perf_counter()
    result = json.loads(tool.run(**params.model_dump()))
    elapsed = round(perf_counter() - start, 3)
    if result["status"] == "error":
        print(json.dumps({"status": "error", "error": result["error"], "elapsed_seconds": elapsed}))
        return 1
    if not args.metrics_only and result["status"] == "ok":
        print("\nGoogle Maps — AI-generated place summary\n")
        print(result["summary"])
        print("\nGoogle Maps sources")
        for source in result["sources"]:
            print(f"[{source['index']}] {source['attribution']}: {source['place_url']}")
            if source["attribution_url"]:
                print(f"    Attribution: {source['attribution_url']}")
            if source["reviews_url"]:
                print(f"    Reviews: {source['reviews_url']}")
        print("\n" + "\n".join(result["limitations"]))
    print(json.dumps({"status": result["status"], "source_count": len(result["sources"]),
                      "elapsed_seconds": elapsed, "requested_sku": "Essentials"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
