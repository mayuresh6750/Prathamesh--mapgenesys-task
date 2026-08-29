# Runbook: Circuit Breaker Manual Control (db-proxy)

**Version:** 1.0  
**Last Updated:** 2024-08-20  
**Owner:** platform-infra-team  
**Escalation:** infra-oncall@company.com  
**PagerDuty Service:** payment-service, auth-service

---

## Overview

This runbook describes how to manually **open** or **close** the circuit breaker
that `payment-service` (and optionally `auth-service`) maintains for `db-proxy`.

Circuit breakers are **automatic** protective mechanisms — they open themselves when
a failure threshold is reached and close automatically when probes succeed. Manual
control is only needed in specific scenarios.

**Manual OPEN (force circuit open):**
- Pre-emptively isolate `db-proxy` while a maintenance window executes
- Prevent retry storms from amplifying an ongoing DB-side incident

**Manual CLOSE (force circuit closed):**
- Root cause is fixed but the circuit hasn't auto-closed yet (probe interval too slow)
- Circuit is stuck open due to a bug in the probe logic

> ⚠️ **Do NOT manually close a circuit if the underlying issue is not resolved.**
> A premature close will result in immediate retry storm and error rate spike.

---

## Prerequisites

- kubectl exec access to payment-service and/or auth-service pods
- RBAC role: `payments-operator` or `infra-operator`
- Slack notification to `#incident-response` required before any manual circuit state change
- Confirm with root-cause owner that DB-side fix is complete before forcing CLOSE

---

## Steps

### Query Current Circuit Breaker State

```bash
# Via payment-service management endpoint
kubectl exec -it deploy/payment-service -n production -- \
  curl -s http://localhost:8081/management/circuit-breakers | jq .
```

Expected output:
```json
{
  "db-proxy": {
    "state": "OPEN",
    "failure_count": 5,
    "last_failure_at": "2024-11-15T14:19:00Z",
    "half_open_retry_at": "2024-11-15T14:19:30Z",
    "probe_success_count": 0
  }
}
```

### Force Circuit OPEN (Maintenance Mode)

```bash
kubectl exec -it deploy/payment-service -n production -- \
  curl -X POST http://localhost:8081/management/circuit-breakers/db-proxy/open \
  -H "Content-Type: application/json" \
  -d '{"reason": "Manual open for db-proxy pool reset — INC-2024-001", "operator": "oncall-engineer"}'
```

```bash
# Also open on auth-service if needed
kubectl exec -it deploy/auth-service -n production -- \
  curl -X POST http://localhost:8081/management/circuit-breakers/db-proxy/open \
  -H "Content-Type: application/json" \
  -d '{"reason": "Manual open for db-proxy pool reset — INC-2024-001"}'
```

### Force Circuit CLOSE (After Fix Confirmed)

> ✅ Only execute after confirming pool utilization < 60% via db-proxy admin API.

```bash
kubectl exec -it deploy/payment-service -n production -- \
  curl -X POST http://localhost:8081/management/circuit-breakers/db-proxy/close \
  -H "Content-Type: application/json" \
  -d '{"reason": "DB pool reset confirmed complete — INC-2024-001 resolved"}'
```

After forcing CLOSE, monitor for 2 minutes:
```bash
kubectl logs -n production -l app=payment-service -f | grep -E "circuit|ERROR|pool"
```

If error rate returns above 5% within 2 minutes, the underlying fix is incomplete.
Re-open the circuit and escalate to the DB team.

---

## Rollback

If manual CLOSE triggers renewed errors:
1. Immediately force OPEN again:
   ```bash
   kubectl exec -it deploy/payment-service -n production -- \
     curl -X POST http://localhost:8081/management/circuit-breakers/db-proxy/open \
     -d '{"reason": "Emergency re-open — close was premature"}'
   ```
2. Notify `#incident-response`
3. Re-execute DB pool verification before attempting close again

---

## Blast Radius

| Action | Component | Impact | Severity |
|--------|-----------|--------|----------|
| Force OPEN | payment-service | All DB-dependent payment requests fail fast (503) | High |
| Force OPEN | auth-service | All DB-dependent auth requests fail fast (503) | High |
| Force CLOSE (premature) | payment-service, auth-service | Retry storm if DB not ready | Critical |
| Force CLOSE (correct timing) | payment-service, auth-service | Service resumes normal operation | Positive |

---

## Automatic Circuit Breaker Behavior

The circuit breaker state machine transitions:

```
CLOSED ──(5 consecutive failures)──► OPEN
OPEN ──(30 second probe interval)──► HALF-OPEN
HALF-OPEN ──(probe succeeds)──► CLOSED
HALF-OPEN ──(probe fails)──► OPEN
```

Default thresholds (payment-service):
- Open threshold: 5 consecutive failures
- Half-open probe interval: 30 seconds
- Close threshold: 3 consecutive probe successes
