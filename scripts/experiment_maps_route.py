"""Direct smoke test of the CrewAI Maps Route Tool (no LLM calls)."""

import argparse
import json
import logging
from time import perf_counter

from trip_planner.config.settings import get_settings
from trip_planner.tools.maps_route import MapsRouteTool

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", default="Tbilisi, Georgia")
    parser.add_argument("--destination", default="Stepantsminda, Georgia")
    parser.add_argument(
        "--travel-mode", choices=["DRIVE", "WALK", "TRANSIT", "BICYCLE"], default="DRIVE",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        get_settings().get_api_key("google_maps")
    except ValueError:
        parser.error("Set GOOGLE_MAPS_API_KEY in your environment or project .env.")

    tool = MapsRouteTool(max_usage_count=1)
    started = perf_counter()
    result = json.loads(tool.run(
        origin=args.origin, destination=args.destination, travel_mode=args.travel_mode,
    ))
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if result["status"] in ("ok", "partial_match"):
        print(f"Distance: {result['distance_meters'] / 1000:.2f} km")
        print(f"Duration: {result['duration_seconds'] / 60:.1f} minutes")
        print("Source: Google Maps")
    print(f"Elapsed: {perf_counter() - started:.3f}s")
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
