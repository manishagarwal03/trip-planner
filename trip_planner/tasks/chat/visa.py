"""Conversational visa research task."""
from trip_planner.agents.visa import VisaAgent
from trip_planner.models.visa import VisaResearchReport
from trip_planner.tasks.base import ResearchTask
from trip_planner.services.visa_authority import authority_hints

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
Research each distinct passport nationality separately; do not infer all family members share the same visa or residence status. Distinguish ordinary entry, e-visa, visa on arrival and conditional residence-permit exemption. Check permit validity, permitted stay, travel dates, purpose and any additional conditions when applicable. Check transit only when the itinerary or latest question makes it relevant. Never request passport numbers or document images.
Use entry_requirements for nationality-specific rules and additional_documents for supplementary sourced documents. Each requirement or document must reference an extracted official source. Use conditional_exemption when permission depends on a qualifying residence permit or other exemption; status must not contradict conditions. Unknown or conflicting eligibility is unresolved. Prefer government-controlled HTTPS domains over travel blogs; cite extracted official evidence for each entry. General findings must also cite extracted evidence. Do not repeat structured entries in findings.
For supported destinations, target the reviewed authority domains below in focused searches.
Only evidence from the destination’s listed authority can support a status;
for unlisted or unclear destinations, report unresolved and direct the user to the official authority.
Do not claim a rule in limitations when it lacks evidence.
For each entry, supply rule_quotes copied exactly from the extracted source:
the general rule AND any exception paragraph/list identifying who is subject to
additional conditions. Check whether the explicitly stated passport nationality
belongs to that list before applying an exception. If the list is missing or
truncated, report unresolved. Each conditions item must be a short exact excerpt from one of rule_quotes; do not paraphrase it. Conditions must reflect only rules applicable to
that nationality, not conditions for other nationalities. For required_documents,
supply document_quotes proving these documents apply to the selected eligibility
route (visa-exempt border entry versus a visa application); visa application
checklists are not visa-exempt entry requirements. Each required_documents item must be a short exact excerpt of document_quotes. If no clearly applicable document scope exists, leave documents empty. Keep findings and
additional_documents empty; use entry_requirements for the scoped answer.
Do not present a rule for a traveller whose nationality or residence is inferred.
""" + authority_hints()