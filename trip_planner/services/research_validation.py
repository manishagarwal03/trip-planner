"""Remove fabricated or cross-task citations before using structured outputs.

This validates provenance, not semantic entailment. Search evidence is not
live inventory, and a source can be stale or interpreted incorrectly.
"""
from trip_planner.models.transportation import TransportationMode
from trip_planner.services.research import ResearchSession


def sanitize_discovery(result, session: ResearchSession):
    for candidate in result.candidates:
        candidate.evidence_ids = session.valid_ids(candidate.evidence_ids, {"search", "extract"})
    return result


def sanitize_primary(result, session: ResearchSession, max_options: int):
    for assessment in result.assessments:
        assessment.options = assessment.options[:max_options]
        for option in assessment.options:
            kinds = {"search", "extract"} if option.mode == TransportationMode.FLIGHT else None
            option.evidence_ids = session.valid_ids(option.evidence_ids, kinds)
            option.flight_duration_evidence_ids = session.valid_ids(
                option.flight_duration_evidence_ids, {"search", "extract"}
            )
            option.nonstop_evidence_ids = session.valid_ids(
                option.nonstop_evidence_ids, {"search", "extract"}
            )
            option.cost_evidence_ids = session.valid_ids(option.cost_evidence_ids, {"search", "extract"})
            if not option.cost_evidence_ids:
                option.estimated_round_trip_group_cost = None
            option.evidence_ids = list(dict.fromkeys(
                option.evidence_ids + option.flight_duration_evidence_ids + option.nonstop_evidence_ids
            ))
            if option.mode == TransportationMode.FLIGHT:
                if not option.flight_duration_evidence_ids:
                    option.estimated_max_flight_segment_hours = None
                if not option.nonstop_evidence_ids:
                    option.nonstop = None
            if not option.evidence_ids:
                option.estimated_round_trip_group_cost = None
                option.estimated_door_to_door_hours = None
                option.verification_requirements.append("No retrieved evidence supports this option.")
    return result


def sanitize_local(result, session: ResearchSession):
    for assessment in result.assessments:
        assessment.evidence_ids = session.valid_ids(assessment.evidence_ids, {"search", "extract"})
        for option in assessment.mobility_options:
            option.evidence_ids = session.valid_ids(option.evidence_ids)
        for journey in assessment.regional_journeys:
            journey.evidence_ids = session.valid_ids(journey.evidence_ids)
            if not journey.evidence_ids:
                journey.estimated_duration_hours = None
                journey.estimated_distance_km = None
                journey.considerations.append("Route estimates unavailable from retrieved evidence.")
        if not assessment.evidence_ids:
            assessment.verification_requirements.append(
                "Restrictions, licence, rental and safety information is unverified; consult official sources."
            )
            assessment.estimated_group_ground_cost = None
    return result
