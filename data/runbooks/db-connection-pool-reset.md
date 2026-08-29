# Runbook: DB Connection Pool Reset

**Version:** 2.1  
**Last Updated:** 2024-09-15  
**Owner:** platform-infra-team  
**Escalation:** infra-oncall@company.com → db-team@company.com  
**PagerDuty Service:** db-proxy

---

## Overview

This runbook describes how to reset the `db-proxy` connection pool and tune
`max_connections` to resolve a **DB connection pool exhaustion** incident.

This is the **correct remediation** for incidents where:
- `pool exhausted` errors appear in `payment-service` or `auth-service` logs
- `db-proxy` metrics show `connection_pool_utilization_pct > 90%`
- Pod restarts of upstream services do NOT reduce error rates
- `pool_wait_queue_depth > 20` is sustained

> ✅ **This runbook fixes the root cause** — it resets the pool on the DB side,
> which immediately frees connections for all upstream services.

---

## Prerequisites

- SSH or kubectl exec access to the `db-proxy` admin interface
- RBAC role: `infra-operator` or higher
- Slack: notify `#incident-response` and `#db-team` before executing
- **Blast radius:** Both `payment-service` AND `auth-service` will experience a
  brief (~5 second) connection interruption during pool reset. Coordinate timing.

---

## Steps

### 1. Confirm Pool Exhaustion

```bash
# Check live pool status via db-proxy admin API
curl -s http://db-proxy.production.svc:8080/admin/pool/status | jq .
```

Expected (exhausted state):
```json
{
  "pool_size": 100,
  "active": 98,
  "idle": 2,
  "waiting": 47,
  "utilization_pct": 98,
  "slow_queries_per_min": 32
}
```

### 2. Identify Stale Connections (Optional but Recommended)

```bash
# List long-running connections that may be holding pool slots
curl -s http://db-proxy.production.svc:8080/admin/connections/long-running?min_age_sec=120 | jq .
```

Note the `connection_id` values — you can selectively kill these (Step 3b) instead
of a full reset if < 10 stale connections are identified.

### 3a. Full Pool Reset (Recommended for Exhaustion)

```bash
# Reset the entire connection pool — all connections are gracefully closed and re-established
curl -X POST http://db-proxy.production.svc:8080/admin/pool/reset \
  -H "Content-Type: application/json" \
  -H "X-Auth-Token: ${DB_PROXY_ADMIN_TOKEN}" \
  -d '{"drain_timeout_sec": 10, "notify_clients": true}'
```

Expected response:
```json
{
  "status": "reset_initiated",
  "connections_closed": 98,
  "drain_timeout_sec": 10,
  "estimated_recovery_sec": 15
}
```

> ⚠️ **Brief disruption:** Upstream services will see ~5–15 seconds of connection
> errors while the pool drains and re-establishes. This is expected and recovers
> automatically.

### 3b. Selective Stale Connection Kill (Alternative)

```bash
# Kill only long-running stale connections (less disruptive)
curl -X POST http://db-proxy.production.svc:8080/admin/connections/kill \
  -H "Content-Type: application/json" \
  -H "X-Auth-Token: ${DB_PROXY_ADMIN_TOKEN}" \
  -d '{"connection_ids": [<id1>, <id2>], "reason": "stale connection — pool exhaustion remediation"}'
```

### 4. Tune max_connections (Permanent Fix)

If this is a recurring issue, increase the pool size temporarily:

```bash
curl -X PATCH http://db-proxy.production.svc:8080/admin/config \
  -H "Content-Type: application/json" \
  -H "X-Auth-Token: ${DB_PROXY_ADMIN_TOKEN}" \
  -d '{"max_connections": 150, "connection_timeout_ms": 5000}'
```

> **Note:** This is a temporary measure. Open a Jira ticket for the platform team
> to tune PostgreSQL `max_connections` and review the application's connection
> acquisition pattern. Typical fix: implement connection pooling at the application
> level (e.g., PgBouncer in transaction mode).

### 5. Verify Recovery

```bash
# Check pool status — should show utilization dropping
watch -n 5 'curl -s http://db-proxy.production.svc:8080/admin/pool/status | jq "{active,idle,waiting,utilization_pct}"'

# Check payment-service error rate
kubectl logs -n production -l app=payment-service --tail=20 | grep -E "ERROR|pool"
```

Recovery indicators:
- `utilization_pct` drops below 60% within 30 seconds
- `pool_wait_queue_depth` returns to 0
- `payment-service` error rate drops below 1% within 2 minutes
- `auth-service` latency returns to < 50ms

### 6. Close Circuit Breaker (if Applicable)

If the payment-service circuit breaker was OPEN, it will automatically transition
to HALF-OPEN and close after the first successful probe. No manual action needed
unless it remains OPEN after 5 minutes (see `circuit-breaker-open` runbook).

### 7. Update Incident

Post to `#incident-response`: "DB connection pool reset complete. Pool utilization
at X%. Monitoring for 10 minutes before resolving."

---

## Rollback

The pool reset is **inherently reversible** — if the reset makes things worse:

1. The pool will self-heal as upstream services re-establish connections normally
2. If `max_connections` was increased and causes PostgreSQL memory pressure:
   ```bash
   curl -X PATCH http://db-proxy.production.svc:8080/admin/config \
     -H "X-Auth-Token: ${DB_PROXY_ADMIN_TOKEN}" \
     -d '{"max_connections": 100}'
   ```
3. If db-proxy is unresponsive after reset, restart db-proxy pod:
   ```bash
   kubectl rollout restart deployment/db-proxy -n production
   ```
   > ⚠️ This will affect BOTH payment-service AND auth-service for ~30 seconds.

---

## Blast Radius

| Component | Impact | Duration | Severity |
|-----------|--------|----------|----------|
| payment-service | Connection errors during pool drain | ~15 sec | Medium |
| auth-service | Connection errors during pool drain | ~15 sec | Medium |
| db-proxy | Pool reset (no restart) | ~15 sec | Low |
| api-gateway | Proxy errors cascade during drain window | ~15 sec | Medium |
| kafka | None — does not use db-proxy | None | None |

**Affected users:** ~100% of checkout and login requests for ~15 seconds.
This is acceptable — it's better than the current 100% failure rate.

---

## Root Cause Analysis Notes

Common causes of pool exhaustion:
1. **Long-running transactions:** Application holding connections without releasing
2. **Connection leak:** Application not closing connections in error paths
3. **Traffic spike:** Genuine demand spike exceeding pool capacity
4. **Slow queries:** Queries blocking connections (look for missing indexes)
5. **Deadlocks:** Circular waits holding connections indefinitely

For INC-2024-001: suspected cause is a slow query on `orders` table (missing index)
holding connections and causing backlog. Permanent fix requires index creation.
