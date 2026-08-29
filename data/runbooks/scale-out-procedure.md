# Runbook: Scale-Out Payment Service

**Version:** 1.1  
**Last Updated:** 2024-10-15  
**Owner:** payments-team  
**Escalation:** payments-oncall@company.com  
**PagerDuty Service:** payment-service

---

## Overview

This runbook describes how to horizontally scale the `payment-service` deployment
from its default 3 replicas up to 6 replicas (or higher, up to max 10) to handle
traffic spikes or reduce per-pod load during incidents.

> ⚠️ **IMPORTANT — Do NOT scale out to fix DB pool exhaustion.**
>
> Adding more pods increases the number of DB connections demanded from `db-proxy`.
> If the pool is already exhausted at 98/100, scaling from 3→6 pods will worsen
> the pool exhaustion immediately. Each new pod will attempt to acquire connections
> and be rejected.
>
> **Correct order if DB pool exhaustion is active:**
> 1. Fix pool exhaustion first (`db-connection-pool-reset` runbook)
> 2. THEN scale out if sustained traffic warrants it

**Use when:**
- Traffic spike is the root cause (not DB pool exhaustion)
- Per-pod CPU or memory is high but DB is healthy
- You need more processing headroom after fixing the root cause

---

## Prerequisites

- kubectl access to `production` cluster
- RBAC role: `payments-operator` or higher
- HPA (HorizontalPodAutoscaler) check: ensure this doesn't conflict with existing HPA rules
- Verify `db-proxy` has headroom for additional connections before scaling:
  ```bash
  curl -s http://db-proxy.production.svc:8080/admin/pool/status | jq '{active,idle,utilization_pct}'
  ```
  Only proceed if `utilization_pct < 70%`.

---

## Steps

### 1. Check Current State

```bash
kubectl get deployment payment-service -n production
kubectl get hpa payment-service -n production 2>/dev/null || echo "No HPA configured"
```

If an HPA exists, check its current `REPLICAS` vs `MAXREPLICAS`. If at max, the
HPA is already handling scale-out — do not manually override.

### 2. Scale the Deployment

```bash
# Scale from 3 to 6 replicas
kubectl scale deployment/payment-service -n production --replicas=6
```

### 3. Monitor Rollout

```bash
# Watch pods come up
kubectl get pods -n production -l app=payment-service -w
```

All 6 pods should reach `Running` status within ~90 seconds (image is pre-pulled).

### 4. Verify Load Distribution

```bash
# Check logs from new pods to confirm they're receiving traffic
kubectl logs -n production -l app=payment-service --tail=5 --prefix
```

### 5. Verify Metrics

Monitor for 5 minutes:
- CPU per pod should drop proportionally (3→6 pods = ~50% CPU reduction per pod)
- Request latency (p99) should return below SLO threshold of 500ms
- Error rate should return below 1%

### 6. Update Incident & HPA Config

Post to `#incident-response`: "Payment-service scaled to 6 replicas. Monitoring."

If this was a traffic-driven scale-out (not incident-driven), open a Jira ticket to
update the HPA `minReplicas` so the cluster auto-maintains 4+ replicas during
business hours.

---

## Scale Back Down (After Incident Resolution)

```bash
# Restore to default 3 replicas (typically during off-peak hours)
kubectl scale deployment/payment-service -n production --replicas=3
```

Monitor for 2 minutes after scale-down to ensure no traffic drop.

---

## Rollback

If scaling up causes unexpected issues (e.g., DB pool exhaustion from additional connections):
```bash
kubectl scale deployment/payment-service -n production --replicas=3
```

---

## Blast Radius

| Component | Impact | Severity |
|-----------|--------|----------|
| payment-service | Brief scheduling delay while new pods start | Minimal |
| db-proxy | Each new pod opens ~15 new connections (default pool-per-pod) | **HIGH if pool already strained** |
| api-gateway | None — will route to new pods automatically | None |
| auth-service | None | None |
| k8s node capacity | Ensure node has headroom: check `kubectl top nodes` | Variable |

**DB Connection Math:**
- Default connections per pod: 15
- 3 pods × 15 = 45 connections (baseline)
- 6 pods × 15 = 90 connections
- 10 pods × 15 = 150 connections ← EXCEEDS db-proxy max_connections=100 ⚠️

> If scaling beyond 6 replicas, first increase db-proxy `max_connections` via the
> `db-connection-pool-reset` runbook (Step 4).
