# Runbook: Payment Service Rolling Restart

**Version:** 1.3  
**Last Updated:** 2024-10-01  
**Owner:** payments-team  
**Escalation:** payments-oncall@company.com  
**PagerDuty Service:** payment-service

---

## Overview

This runbook describes the procedure for performing a **rolling restart** of the
`payment-service` Kubernetes pods in the `production` namespace. A rolling restart
replaces pods one-at-a-time without downtime, allowing the service to remain
available throughout.

> ⚠️ **IMPORTANT:** A rolling restart is the **wrong first action** for DB connection
> pool exhaustion. Restarting pods does not fix the underlying pool state on `db-proxy`.
> New pods will reconnect and immediately re-exhaust the pool.
>
> Before restarting: first confirm whether root cause is application-side (use this
> runbook) or DB-side (see `db-connection-pool-reset` runbook).

**Use when:**
- A code deployment introduced a memory leak or deadlock (not DB-side)
- Pods are crash-looping due to application-level exception
- Configuration change requires pod refresh
- Pod restart count is due to OOM or application fault, not DB pool errors

**Do NOT use when:**
- DB connection pool exhaustion is the root cause → use `db-connection-pool-reset`
- DB errors persist after previous pod restart attempts
- `pool exhausted` or `max_connections` appears in logs

---

## Prerequisites

- `kubectl` access to the `production` cluster
- RBAC role: `payments-operator` or higher
- Confirm with `#incident-response` Slack channel before executing in production
- Blast radius: **payment-service pods only** (3 pods normally, max 10)

---

## Steps

### 1. Verify Current Pod State

```bash
kubectl get pods -n production -l app=payment-service
```

Expected output shows 3 Running pods. Note the `RESTARTS` column — if already > 3,
do NOT restart again; escalate to DB investigation.

### 2. Check Recent Error Logs

```bash
kubectl logs -n production -l app=payment-service --tail=50 | grep -E "ERROR|pool|connection"
```

**If you see `pool exhausted` or `max_connections reached`:** STOP. Use `db-connection-pool-reset` runbook instead.

### 3. Execute Rolling Restart

```bash
kubectl rollout restart deployment/payment-service -n production
```

This command triggers a rolling restart. Kubernetes will replace one pod at a time,
waiting for each new pod to pass readiness checks before moving to the next.

### 4. Monitor Rollout Progress

```bash
kubectl rollout status deployment/payment-service -n production --timeout=300s
```

Expected: `deployment "payment-service" successfully rolled out`

### 5. Verify Recovery

```bash
# Check pod status
kubectl get pods -n production -l app=payment-service

# Check error rate (should drop below 1% within 2 minutes of rollout completion)
kubectl logs -n production -l app=payment-service --tail=20
```

Monitor Datadog dashboard: `payment-service / error_rate` — should return to < 0.5%.

### 6. Update Incident

Post to `#incident-response`: "Payment-service rolling restart complete. Monitoring for 5 minutes."

---

## Rollback

Rolling restart has no direct rollback (pods revert to the same image).

If error rate does not improve within 5 minutes post-restart, escalate:
1. Check `db-proxy` logs: `kubectl logs -n production -l app=db-proxy --tail=50`
2. If DB pool exhaustion confirmed, execute `db-connection-pool-reset` runbook
3. Page the database team if pool reset does not resolve within 10 minutes

---

## Blast Radius

| Component | Impact | Severity |
|-----------|--------|----------|
| payment-service | Brief pod-by-pod interruption during rollout | Low |
| api-gateway | 0% — gateway retries during rolling restart | None |
| auth-service | 0% — independent service | None |
| db-proxy | 0% — no DB-side changes | None |
| kafka | 0% — consumer lag may build during restart but self-heals | Minimal |

**Affected users during restart:** ~0.3% of in-flight requests per pod replacement
(k8s graceful termination handles most via connection draining).
