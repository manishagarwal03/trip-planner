"""Vercel entry point. Keep runtime files ephemeral, not in the bundle."""
import os
os.environ["CREWAI_TRACING_ENABLED"] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_STORAGE_DIR"] = "/tmp/trip-planner-crewai"
os.environ["XDG_DATA_HOME"] = "/tmp/trip-planner-data"
os.environ["XDG_CACHE_HOME"] = "/tmp/trip-planner-cache"

from trip_planner.ui.hosted import create_hosted_app

app = create_hosted_app()