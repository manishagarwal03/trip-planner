"""Exercise official source retrieval directly without an LLM."""
import argparse
import json
from time import perf_counter

from trip_planner.services.visa_research import research_visa_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--nationality", required=True, help="Passport country, not passport number")
    parser.add_argument("--residence-country", default="")
    parser.add_argument("--residence-status", default="", help="General permit category only")
    args = parser.parse_args()
    started = perf_counter()
    try:
        result = research_visa_sources(args.destination, args.nationality,
                                       args.residence_country, args.residence_status)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({key: result[key] for key in ("status", "search_calls", "extract_calls")}
                     | {"elapsed_seconds": round(perf_counter() - started, 3),
                        "source_count": len(result["sources"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
