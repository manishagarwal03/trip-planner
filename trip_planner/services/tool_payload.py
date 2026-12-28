"""Model-facing projection only. Never truncate evidence or persist tool data."""
import json


def serialize_tool_payload(kind: str, data: dict, *, compact: bool = True):
    """Return (JSON, size counters) relative to the previous JSON representation.

    The caller has already attached evidence IDs and applied its existing content
    limits. No source text, result ordering, prices, warnings or failures change.
    """
    original = json.dumps(data, ensure_ascii=False)
    projected = dict(data)
    if compact:
        if kind in {"search", "extract"} and data.get("status") in {"ok", "partial"}:
            # The same tool invocation already contains these exact arguments.
            projected.pop("query", None)
            projected.pop("requested_urls", None)
            if "results" in data:
                projected["results"] = []
                for item in data["results"]:
                    source = dict(item)
                    if not source.get("truncated") and not source.get("context_truncated"):
                        source.pop("original_characters", None)
                    projected["results"].append(source)
        elif kind == "places" and "sources" in data:
            # Preserve provider summary, source indices, all attribution links
            # and evidence IDs. The internal place ID is not a citation.
            projected["sources"] = [
                {k: v for k, v in source.items() if k != "place_id"}
                for source in data["sources"]
            ]
        elif kind == "flights" and "options" in data:
            # The app still renders the original validated flight options.
            projected["options"] = [
                {k: v for k, v in option.items() if k != "itinerary_id"}
                for option in data["options"]
            ]
        output = json.dumps(projected, ensure_ascii=False, separators=(",", ":"))
    else:
        output = original
    return output, {"tool": kind, "original_chars": len(original),
                    "returned_chars": len(output)}