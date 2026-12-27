"""Conversational visa research task."""
from trip_planner.agents.visa import VisaAgent
from trip_planner.models.visa import VisaResearchReport
from trip_planner.tasks.base import ResearchTask


class VisaResearchTask(ResearchTask):
    name = "chat_visa"
    agent_class = VisaAgent
    output_model = VisaResearchReport
    search_calls = 2
    extract_calls = 1
    maps_calls = 0
    expected_output = 'A concise VisaResearchReport with only relevant structured fields populated, up to ten generic findings if needed, evidence IDs, limitations and optional follow-up.'
    description = """
Address entry requirements for the specified destination and passport nationalities
and residence status, when relevant. Use official immigration, embassy or
government sources. Search then extract at least one relevant official page
before presenting any actual eligibility rule. If nationality, residence status,
travel document type or other material facts are missing, ask for them. Never
infer nationality from city of residence; never ask for passport number.
No definitive guarantee: specify conditions and need to verify before travel.
If official evidence is unavailable or unclear, say the requirement is unresolved.
Use entry_requirements for nationality-specific rules and additional_documents for supplementary sourced documents. Each requirement or document must reference an extracted official source. Use conditional_exemption when permission depends on a qualifying residence permit or other exemption; status must not contradict conditions. Unknown or conflicting eligibility is unresolved. Prefer government-controlled HTTPS domains over travel blogs; cite extracted official evidence for each entry. General findings must also cite extracted evidence. Do not repeat structured entries in findings.
"""