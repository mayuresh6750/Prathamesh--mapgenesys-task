=== orchestrator ===
State machine: initialized → incident_received (trigger='incident_submitted')

=== orchestrator ===
State machine: incident_received → planning (trigger='planning_started')

=== orchestrator ===
State machine: planning → investigating (trigger='investigation_started')

=== orchestrator ===
State machine: investigating → evidence_gathered (trigger='investigator_evidence_report_received')

=== orchestrator ===
State machine: evidence_gathered → action_planning (trigger='action_planning_started')

=== orchestrator ===
State machine: action_planning → safety_checking (trigger='safety_check_started')

=== orchestrator ===
State machine: safety_checking → executing (trigger='execution_started')

=== orchestrator ===
State machine: executing → validating_outcome (trigger='outcome_validation_started')

=== orchestrator ===
State machine: validating_outcome → resolved (trigger='metrics_confirm_resolution')

