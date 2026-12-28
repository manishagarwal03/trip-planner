"""One bounded direct Route Matrix experiment; no LLM or saved provider output."""
import argparse
import json
from time import perf_counter

from trip_planner.services.maps_route_matrix import (
    MapsRouteMatrixInput, MapsRouteMatrixError, compute_route_matrix,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--place", action="append", required=True,
                        help="Repeat for each origin. Also used as destinations unless specified.")
    parser.add_argument("--destination", action="append",
                        help="Optional rectangular matrix; repeat for each destination.")
    parser.add_argument("--travel-mode", choices=["DRIVE", "WALK", "TRANSIT", "BICYCLE"],
                        default="DRIVE")
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    try:
        params = MapsRouteMatrixInput(origins=args.place, destinations=args.destination,
                                      travel_mode=args.travel_mode)
    except ValueError:
        parser.error("Use 1–5 distinct public locations per axis.")
    requested = len(params.origins) * len(params.destinations or params.origins)
    start = perf_counter()
    try:
        result = compute_route_matrix(**params.model_dump())
    except MapsRouteMatrixError as exc:
        print(json.dumps({"status": "error", "error": str(exc), "requested_elements": requested,
                          "elapsed_seconds": round(perf_counter() - start, 3)}))
        return 1
    elapsed = round(perf_counter() - start, 3)
    if not args.metrics_only:
        print(result.model_dump_json(indent=2))
        print("\nGoogle Maps — estimated travel time in minutes")
        print("Origin rows / destination columns")
        print("     " + " ".join(f"D{i+1:>5}" for i in range(len(result.destinations))))
        for i, row in enumerate(result.duration_seconds):
            cells = " ".join(f"{value/60:6.1f}" if value is not None else "     -" for value in row)
            print(f"O{i+1:<3} {cells}")
        for i, place in enumerate(result.origins):
            print(f"O{i+1}: {place}")
        for i, place in enumerate(result.destinations):
            print(f"D{i+1}: {place}")
    print(json.dumps({"status": result.status, "requested_elements": result.requested_elements,
                      "received_elements": result.received_elements, "usable_elements": result.usable_elements,
                      "provider_requests": 1, "elapsed_seconds": elapsed}))
    return 0 if result.usable_elements else 1


if __name__ == "__main__":
    raise SystemExit(main())
