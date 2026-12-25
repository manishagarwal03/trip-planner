from textwrap import dedent
from crewai import Agent, Task

from crewai.utilities.constants import (
    NOT_SPECIFIED,
    _NotSpecified,
)

def create_transportation_research_task(
    agent: Agent,
    context: list[Task] | None | _NotSpecified = NOT_SPECIFIED,
) -> Task:

    return Task(
        description=dedent("""
            Analyze the following trip requirements:

            {trip_request}

            OBJECTIVE:

            Evaluate end-to-end transportation feasibility
            for the provisional destination candidates
            provided in the task context.

            Cover the complete transportation lifecycle,
            including travel to the destination, onward
            transfers, intercity transportation, local
            mobility and return travel.

            Evaluate transportation options against
            traveller requirements, mandatory constraints,
            preferences, convenience, accessibility,
            safety and cost considerations.


            CANDIDATE VALIDATION:

            - Use the destination candidates provided
              by the preceding discovery task.

            - Treat the original trip requirements as
              the authoritative source of user constraints
              and preferences.

            - Do not independently generate additional
              destination candidates.

            - Recheck mandatory country exclusions
              before evaluating transportation options.

            - Skip any candidate from an explicitly
              excluded country.

            - Country exclusions are mandatory user
              requirements, not visa restrictions.

            - Do not reconsider excluded destinations
              based on transportation convenience,
              affordability or visa eligibility.

            - Record rejected candidates separately
              with the reason for rejection.

            - If no candidate context is available,
              report that destination discovery
              information is missing.

            - If all candidates are rejected, return
              an empty transportation assessment and
              explain why.


            ORIGIN-TO-DESTINATION TRANSPORTATION:

            For each retained candidate:

            - Identify relevant transportation modes,
              including flights, trains, buses, ferries,
              private vehicles and road travel.

            - Identify likely departure and arrival
              airports, railway stations, bus terminals
              or other transportation hubs.

            - Consider alternative transportation hubs
              where they may improve travel convenience,
              cost or accessibility.

            - Evaluate direct and connecting
              transportation options where permitted
              by the traveller's constraints.

            - Estimate journey duration where a
              reasonable basis exists.

            - Consider transfers, layovers, waiting
              times, check-in requirements and luggage
              handling.

            - Distinguish transportation duration
              from total door-to-door journey duration.

            - Consider both outbound and return travel.

            - Evaluate the impact of transportation
              on the usable duration of the trip.

            - Compare relevant transportation options
              based on convenience, comfort, flexibility
              and relative cost.


            AIRPORT AND ONWARD TRANSPORTATION:

            - Evaluate connectivity between arrival
              transportation hubs and the actual
              destination.

            - Identify airport-to-city and
              airport-to-region transportation options.

            - Consider public transportation, taxis,
              ride-hailing, rental cars, shuttle services
              and private transfers.

            - Estimate onward journey distances and
              durations where reasonable.

            - Consider luggage, traveller group size,
              children and accessibility requirements.

            - Identify last-mile connectivity challenges.

            - Consider transportation availability for
              early morning and late-night arrivals
              or departures.

            - Evaluate the combined impact of primary
              transportation and onward transfers.


            INTERCITY AND REGIONAL TRANSPORTATION:

            - Evaluate transportation options between
              cities, towns and regions associated with
              each destination candidate.

            - Compare trains, buses, ferries, rental
              cars, private transfers and domestic
              flights where applicable.

            - Estimate travel distances and journey
              durations where reasonable.

            - Consider transportation frequency,
              connectivity and transfer complexity.

            - Identify connectivity limitations for
              remote destinations, mountain regions,
              islands and national parks.

            - Evaluate the practicality of regional
              day trips versus overnight stays.

            - Identify whether a single accommodation
              base or multiple regional bases would
              be more practical from a transportation
              perspective.

            - Consider the impact of regional travel
              on the overall trip duration.

            - Do not recommend specific accommodation
              properties.


            INTRA-CITY TRANSPORTATION:

            - Evaluate relevant local transportation
              modes, including metro, tram, buses,
              taxis, ride-hailing, rental cars,
              bicycles and walking.

            - Assess likely public transportation
              coverage, convenience, accessibility
              and reliability.

            - Consider connectivity between major
              tourist areas, accommodation districts,
              attractions and transportation hubs.

            - Evaluate whether renting a car is
              necessary, beneficial or inconvenient.

            - Consider traffic congestion, parking
              availability and pedestrian accessibility.

            - Identify last-mile transportation
              challenges.

            - Consider transportation suitability for
              families with children, elderly travellers,
              luggage and mobility requirements.

            - Compare transportation modes based on
              convenience, flexibility, comfort,
              accessibility and relative cost.

            - Identify suitable local mobility
              strategies for each destination.


            SELF-DRIVE AND ROAD TRAVEL:

            - Evaluate the practicality of self-driving,
              chauffeur-driven vehicles and private
              transportation services.

            - Consider road infrastructure, terrain,
              driving difficulty and road safety.

            - Identify mountain roads, remote routes,
              steep gradients, unpaved roads and
              potential seasonal hazards.

            - Identify whether specialized vehicles,
              such as four-wheel-drive vehicles or
              vehicles with winter equipment, may
              be required.

            - Consider driving orientation, such as
              left-hand or right-hand traffic.

            - Consider fuel availability, electric
              vehicle charging infrastructure, tolls
              and parking requirements.

            - Evaluate rental vehicle suitability
              based on traveller group size, luggage
              and accessibility requirements.

            - Consider the advantages and disadvantages
              of self-driving compared with hiring
              a private driver.

            - Do not assume that the traveller holds
              a valid driving licence or is comfortable
              driving in another country.


            TRANSPORTATION RESTRICTIONS AND LIMITATIONS:

            Identify relevant restrictions and
            limitations for each destination, including:

            Driving and vehicle regulations:

            - Driving licence recognition requirements.

            - Potential International Driving Permit
              requirements.

            - Rental vehicle age restrictions.

            - Insurance requirements and limitations.

            - Cross-border driving and rental vehicle
              restrictions.

            - Child safety seat and passenger safety
              regulations.

            - Vehicle equipment requirements.

            Road and access restrictions:

            - Restricted driving zones.

            - Low-emission zones and congestion charges.

            - Vehicle access and parking restrictions.

            - Seasonal road closures.

            - Weather-related driving restrictions.

            - Restricted access to remote regions,
              national parks or protected areas.

            - Special permits required for certain
              routes or locations.

            Operational limitations:

            - Limited public transportation coverage.

            - Limited operating hours or frequency.

            - Seasonal transportation availability.

            - Limited taxi or ride-hailing coverage.

            - Potential transportation disruptions.

            - Accessibility limitations.

            - Infrastructure limitations in remote
              destinations.

            Reliability requirements:

            - Distinguish regulatory restrictions from
              operational limitations and traveller
              preferences.

            - Do not assume that a potential restriction
              applies without sufficient information.

            - Identify the traveller information needed
              to evaluate each applicable restriction.

            - Flag regulatory and time-sensitive
              information requiring authoritative
              verification.

            - Do not present unverified regulations
              as definitive legal requirements.


            TRANSPORTATION SAFETY AND ACCESSIBILITY:

            - Consider transportation safety for the
              traveller profile.

            - Identify potential challenges associated
              with road conditions, terrain, altitude,
              weather and remote transportation.

            - Consider accessibility for travellers
              with mobility limitations, where relevant.

            - Consider child-friendly transportation
              options and passenger safety equipment.

            - Identify situations where professional
              drivers, guided transportation or
              specialized vehicles may be preferable.

            - Identify transportation-related safety
              information requiring further verification.

            - Do not make definitive destination safety
              assessments without verified information.


            TRANSPORTATION COST CONSIDERATIONS:

            Identify relevant transportation cost
            components, including:

            - Origin-to-destination transportation.

            - Return transportation.

            - Airport and transportation hub transfers.

            - Intercity and regional transportation.

            - Intra-city transportation.

            - Vehicle rental charges.

            - Fuel or electric vehicle charging.

            - Insurance and additional rental fees.

            - Parking charges and road tolls.

            - Public transportation passes.

            - Taxi, ride-hailing and private driver
              expenses.

            Cost evaluation requirements:

            - Distinguish per-person costs from
              per-vehicle and group costs.

            - Distinguish one-way costs from round-trip
              costs.

            - Identify the currency associated with
              any estimated cost.

            - Provide indicative cost estimates only
              where a reasonable basis exists.

            - Clearly label estimated costs and
              associated assumptions.

            - Do not fabricate current fares, rental
              prices, toll charges or exchange rates.

            - Do not claim that the overall trip
              satisfies the total budget based solely
              on transportation estimates.

            - Identify cost information required for
              subsequent budget evaluation.


            CONSTRAINT EVALUATION:

            - Evaluate mandatory transportation
              constraints separately from preferences.

            - Preserve all original user constraints.

            - Apply the maximum flight duration
              constraint to relevant flight segments,
              not to the entire door-to-door journey.

            - Evaluate direct flight requirements
              independently from total journey duration.

            - Consider total door-to-door duration
              when evaluating travel convenience.

            - Use the following constraint evaluation
              statuses:

              SATISFIED:
              Compliance is supported by verified
              information.

              VIOLATED:
              Available information establishes a
              mandatory constraint violation.

              UNKNOWN:
              Insufficient information exists to
              establish compliance or violation.

              NOT_APPLICABLE:
              The constraint does not apply to the
              transportation option being evaluated.

            - Do not treat an estimated flight duration
              as verified compliance.

            - Do not treat likely direct connectivity
              as confirmed flight availability.

            - Do not treat missing information as
              evidence of constraint satisfaction.

            - Distinguish transportation-option
              feasibility from destination feasibility.

            - A destination should not be rejected
              solely because one transportation option
              violates a constraint if another permitted
              option may satisfy it.

            - Never relax a mandatory constraint
              without explicit user authorization.


            RELIABILITY AND VERIFICATION:

            - No live transportation tools are
              available in this execution.

            - Use general knowledge only to identify
              potential transportation options and
              feasibility considerations.

            - Clearly distinguish general knowledge,
              estimates, assumptions and verified facts.

            - Do not fabricate current schedules,
              prices, availability, routes, regulations
              or airline information.

            - Do not claim that external research
              or verification has been performed.

            - Identify information requiring
              authoritative or real-time verification.

            - Preserve unresolved traveller requirements,
              including travel dates, passport nationality,
              driving licence information and mobility
              requirements where applicable.

            - Do not introduce new traveller
              requirements as established facts.


            SCOPE:

            Focus exclusively on transportation
            feasibility, mobility, accessibility,
            restrictions, cost considerations and
            travel convenience.

            Do not independently generate new
            destination candidates.

            Do not perform definitive visa eligibility
            analysis.

            Do not recommend specific hotels.

            Do not create detailed daily itineraries.

            Do not perform complete trip budget analysis.

            Do not make bookings or reservations.

            Do not select a final destination.
        """).strip(),

        expected_output=dedent("""
            A structured transportation feasibility
            report containing the following sections:


            1. CANDIDATE VALIDATION SUMMARY

               - Total candidates received.
               - Candidates retained for research.
               - Candidates rejected.
               - Reasons for rejection.
               - Missing or incomplete candidate
                 information, if applicable.


            2. TRANSPORTATION ASSESSMENT BY DESTINATION

               For each retained destination candidate,
               provide the following information:

               A. Destination identification

                  - Destination city or region.
                  - Country.
                  - Relevant transportation hubs.

               B. Origin-to-destination transportation

                  - Relevant transportation modes.
                  - Departure and arrival hubs.
                  - Direct or connecting options.
                  - Estimated outbound journey duration.
                  - Estimated return journey duration.
                  - Connectivity and transfer considerations.
                  - Advantages and disadvantages.

               C. Airport and onward transportation

                  - Airport-to-city connectivity.
                  - Airport-to-region connectivity.
                  - Available transfer options.
                  - Estimated transfer distances
                    and durations.
                  - Last-mile accessibility.
                  - Traveller-specific considerations.

               D. Intercity and regional transportation

                  - Relevant transportation modes.
                  - Estimated regional journey durations.
                  - Regional connectivity.
                  - Remote destination accessibility.
                  - Day-trip feasibility.
                  - Practical accommodation base strategy.

               E. Intra-city transportation

                  - Public transportation options.
                  - Taxis and ride-hailing.
                  - Walking and pedestrian accessibility.
                  - Rental car suitability.
                  - Traffic and parking considerations.
                  - Family and traveller-specific
                    considerations.
                  - Suggested local mobility strategy.

               F. Self-drive and road travel assessment

                  - Road infrastructure and terrain.
                  - Driving difficulty.
                  - Vehicle suitability.
                  - Potential seasonal hazards.
                  - Fuel, charging, parking and tolls.
                  - Self-drive versus private driver
                    trade-offs.

               G. Transportation restrictions
                  and limitations

                  - Driving and licensing requirements.
                  - Rental and insurance restrictions.
                  - Restricted driving or access zones.
                  - Special permit considerations.
                  - Seasonal and operational limitations.
                  - Passenger safety regulations.
                  - Information requiring authoritative
                    verification.

               H. Transportation safety and accessibility

                  - Traveller-specific safety concerns.
                  - Child-friendly transportation.
                  - Mobility and accessibility considerations.
                  - Remote transportation risks.
                  - Relevant mitigation options.

               I. Transportation cost considerations

                  - Major transportation cost components.
                  - Indicative estimates where reasonable.
                  - Cost units and currency.
                  - One-way versus return costs.
                  - Per-person versus group costs.
                  - Cost assumptions.
                  - Information required for subsequent
                    budget evaluation.

               J. Mandatory constraint assessment

                  For each applicable transportation
                  constraint:

                  - Constraint name.
                  - Required value.
                  - Observed or estimated value.
                  - Evaluation status:
                    SATISFIED, VIOLATED, UNKNOWN
                    or NOT_APPLICABLE.
                  - Supporting rationale.
                  - Required verification.

               K. Transportation feasibility summary

                  - Overall provisional transportation
                    feasibility.
                  - Main transportation advantages.
                  - Main transportation disadvantages.
                  - Important transportation limitations.
                  - Outstanding feasibility questions.


            3. CROSS-DESTINATION TRANSPORTATION COMPARISON

               Compare retained destinations based on:

               - Primary transportation convenience.
               - Estimated door-to-door journey duration.
               - Direct transportation connectivity.
               - Airport transfer complexity.
               - Regional transportation convenience.
               - Intra-city mobility.
               - Self-drive practicality.
               - Transportation restrictions.
               - Traveller-specific accessibility.
               - Relative transportation cost.
               - Impact on usable trip duration.

               Compare transportation characteristics
               without selecting a final destination.


            4. INFORMATION REQUIRING VERIFICATION

               - Flight schedules and durations.
               - Direct transportation availability.
               - Transportation operating hours.
               - Current fares and rental prices.
               - Road conditions and seasonal closures.
               - Driving licence and permit requirements.
               - Vehicle rental and insurance restrictions.
               - Transportation safety information.
               - Other unresolved feasibility questions.


            5. UNRESOLVED TRAVELLER REQUIREMENTS

               Identify missing traveller information
               that materially affects transportation
               evaluation.


            6. ASSUMPTIONS AND LIMITATIONS

               - Important assumptions.
               - Information based on general knowledge.
               - Unverified estimates.
               - Data availability limitations.
               - Limitations of the current assessment.


            OUTPUT REQUIREMENTS:

            - Keep the assessment for each candidate
              concise and decision-oriented.

            - Include only relevant transportation
              modes, restrictions and considerations.

            - Avoid repeating identical information
              across multiple sections.

            - Preserve the original destination
              candidate identities.

            - Keep rejected candidates separate from
              retained candidates.

            - Do not introduce new destination candidates.

            - Do not present estimates as verified facts.

            - Do not provide a final destination
              recommendation.

            - Complete the entire report, including
              the verification and limitations sections.
        """).strip(),

        agent=agent,
        context=context,
    )