"""Validate and inspect Phase 4C dataset, without any API calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from trip_planner.evaluation.dataset import DEFAULT_DATASET, load_dataset, select_cases

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--suite", choices=["smoke", "regression", "challenge", "live"])
    parser.add_argument("--case", action="append", help="Select case ID (repeatable)")
    parser.add_argument("--details", action="store_true", help="Show prompts and expectations")
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
        cases = select_cases(dataset, suite=args.suite, case_ids=args.case)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "schema_version": dataset.schema_version,
        "dataset_version": dataset.dataset_version,
        "reference_date": str(dataset.reference_date),
        "cases": len(cases),
        "turns": sum(len(case.turns) for case in cases),
        "suites": dict(Counter(c.suite for c in cases)),
        "profiles": dict(Counter(c.profile for c in cases)),
        "selected": [c.model_dump(mode="json") if args.details else {
            "id": c.id, "title": c.title, "suite": c.suite,
            "profile": c.profile, "turns": len(c.turns)
        } for c in cases],
        "provider_calls": 0,
    }, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())