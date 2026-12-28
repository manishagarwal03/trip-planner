"""One optional live Maps Experience route request; print attributed result only."""
import argparse
from time import perf_counter
import json

from trip_planner.services.maps_experience_route import compute_experience_route, MapsExperienceRouteError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--origin", required=True)
    p.add_argument("--destination", required=True)
    p.add_argument("--travel-mode", choices=["DRIVE", "WALK", "TRANSIT", "BICYCLE"], default="DRIVE")
    args = p.parse_args()
    started = perf_counter()
    try:
        result = compute_experience_route(args.origin, args.destination, args.travel_mode)
    except (MapsExperienceRouteError, ValueError):
        print(json.dumps({"status": "error", "elapsed_seconds": round(perf_counter()-started, 3)}))
        return 1
    print(result.model_dump_json(indent=2))
    print(json.dumps({"status": result.status, "elapsed_seconds": round(perf_counter()-started, 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())