"""Owner-only export through Redis REST credentials; no public export endpoint."""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
from secrets import token_hex

from dotenv import load_dotenv

from trip_planner.ui.hosted_store import RedisREST
from trip_planner.ui.hosted_evaluation import EvaluationStore, summarize, utcnow


def write_private(path, value):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                   "w", encoding="utf-8") as out:
        out.write(value)


def export(store, root):
    rows = store.export_rows()
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / (utcnow().strftime("%Y%m%d_%H%M%SZ") + "_" + token_hex(3))
    path.mkdir(mode=0o700)
    (path/"turns").mkdir(mode=0o700)
    per_trip = defaultdict(int)
    for number, row in enumerate(rows, 1):
        per_trip[row["trip_id"]] += 1
        row["turn"] = per_trip[row["trip_id"]]
        row["export_index"] = number
        write_private(path/"turns"/f"turn_{number:04}.json", json.dumps(row, indent=2, ensure_ascii=False)+"\n")
    summary = summarize(rows)
    write_private(path/"summary.json", json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
    write_private(path/"execution.jsonl", "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    conversation = ["# Hosted beta — consented quality-review turns\n\n",
                    "Records are ordered by time. Trip IDs group conversations; unchecked/expired turns are absent.\n\n"]
    for row in rows:
        conversation.extend([f'## {row["trip_id"]} · Turn {row["turn"]}\n\n',
                             f'**User**\n\n{row["prompt"]}\n\n',
                             f'**Assistant**\n\n{row["reply"] or "[Reply omitted]"}\n\n'])
        if row.get("feedback"):
            conversation.append(f'Feedback: {row["feedback"]["rating"]}\n\n')
    write_private(path/"conversation.md", "".join(conversation))
    return path, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-local-retention", action="store_true",
                        help="Confirm permission to retain private plaintext evaluation exports locally.")
    parser.add_argument("--output-dir", default="artifacts/hosted_evaluations")
    args = parser.parse_args()
    if not args.confirm_local_retention:
        parser.error("Confirm permission to export retained evaluation records locally.")
    # Load project-root configuration without overriding explicit shell settings.
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    required = ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN", "TRIP_SESSION_KEY")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        parser.exit(1, "Missing required environment variables: " + ", ".join(missing)
                    + ". Configure them in .env or your shell.\n")

    try:
        store = EvaluationStore(RedisREST(os.environ["UPSTASH_REDIS_REST_URL"],
                                           os.environ["UPSTASH_REDIS_REST_TOKEN"]),
                                os.environ["TRIP_SESSION_KEY"].encode())
        path, summary = export(store, args.output_dir)
    except Exception:
        parser.exit(1, "Export failed. Verify Redis REST credentials, encryption key and local directory. No provider exception printed.\n")
    print(f"Exported {summary['turns']} consented turns to {path}")
    print("Keep the exported files private and delete them after the approved review period.")


if __name__ == "__main__":
    main()
