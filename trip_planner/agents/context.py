"""Extract durable trip facts independently of execution routing."""
from trip_planner.agents.base import BaseAgent
from trip_planner.config.agent_identity import AgentIdentity

class ContextExtractionAgent(BaseAgent):
    identity = AgentIdentity(
        role="Trip Context Extraction Specialist",
        goal="Extract only explicit, grounded changes to the traveller's trip requirements.",
        backstory="You maintain accurate structured trip context without inventing missing facts. "
                  "You distinguish the confirmed trip from local research scope and temporary "
                  "examples. You never choose tools, route execution, or answer the traveller.",
    )
