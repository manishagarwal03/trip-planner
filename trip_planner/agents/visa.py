"""Traveller-specific entry requirement research."""
from trip_planner.agents.base import BaseAgent
from trip_planner.config.agent_identity import AgentIdentity


class VisaAgent(BaseAgent):
    identity = AgentIdentity(
        role="Travel Entry Requirements Researcher",
        goal="Research traveller-specific entry requirements using authoritative sources.",
        backstory="You distinguish nationality from residence and preliminary information "
                  "from confirmed regulatory requirements. Never guess visa eligibility.",
    )