"""
src/rag/knowledge_graph.py

NetworkX-based service knowledge graph for the Mini Agentic AI Platform.

Builds a heterogeneous directed graph from the synthetic infrastructure metadata:
  - Service nodes (with all metadata as node attributes)
  - Runbook nodes (linked to services via "documented_by" edges)
  - Owner nodes (linked to services via "owned_by" edges)
  - Service→Service dependency edges (from dependency_graph.json)

The graph provides O(1) lookups for service ownership/runbooks and efficient
BFS-based blast radius analysis using NetworkX's reversed-graph traversal.

Design: Blast radius is computed on a SERVICE-ONLY subgraph (excludes runbook
and owner nodes) so that traversal counts only true service dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class BlastRadiusReport(BaseModel):
    """Report of how many services are impacted if a given service fails.

    risk_level is derived from total_count:
      LOW    → 0–1 affected services
      MEDIUM → 2 affected services
      HIGH   → ≥ 3 affected services (equals MAX_BLAST_RADIUS in our config)
    """

    service: str = Field(description="The failing service that triggered the analysis.")
    affected_services: list[str] = Field(
        description="Names of all services transitively impacted.",
    )
    critical_paths: list[list[str]] = Field(
        description="Shortest dependency paths from each affected service to the failing service.",
    )
    total_count: int = Field(description="Total number of affected services.")
    depth_used: int = Field(description="BFS depth used for this analysis.")
    risk_level: str = Field(
        description="Derived risk level: 'LOW' | 'MEDIUM' | 'HIGH'.",
    )


# ---------------------------------------------------------------------------
# ServiceKnowledgeGraph
# ---------------------------------------------------------------------------


class ServiceKnowledgeGraph:
    """Heterogeneous directed graph of services, runbooks, and owners.

    Nodes:
      - type="service": service name, tier, language, replicas, etc.
      - type="runbook": runbook filename, tags
      - type="owner":   email, team

    Edges:
      - service → service:  relation="depends_on"
      - service → runbook:  relation="documented_by"
      - service → owner:    relation="owned_by"
    """

    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()
        self._log = logger.bind(component="knowledge_graph")

    # ------------------------------------------------------------------
    # Factory method
    # ------------------------------------------------------------------

    @classmethod
    def build_from_files(cls, data_dir: str) -> ServiceKnowledgeGraph:
        """Construct the graph from the infra_metadata directory.

        Reads:
          - data/infra_metadata/services.json
          - data/infra_metadata/dependency_graph.json
          - data/infra_metadata/owners.json
          - data/runbooks/*.md  (to discover runbook nodes)

        Args:
            data_dir: Path to the project data/ directory.

        Returns:
            A fully populated ServiceKnowledgeGraph.

        Raises:
            FileNotFoundError: If required metadata files are missing.
        """
        instance = cls()
        root = Path(data_dir).resolve()
        infra_dir = root / "infra_metadata"

        # ── services.json ─────────────────────────────────────────────
        svc_file = infra_dir / "services.json"
        if not svc_file.exists():
            raise FileNotFoundError(f"services.json not found: {svc_file}")

        services_data: dict = json.loads(svc_file.read_text(encoding="utf-8"))
        for svc in services_data.get("services", []):
            name = svc["name"]
            instance._graph.add_node(
                name,
                type="service",
                **{k: v for k, v in svc.items() if k != "name"},
            )

        instance._log.info(
            "graph_services_loaded",
            count=len(services_data.get("services", [])),
        )

        # ── dependency_graph.json ──────────────────────────────────────
        dep_file = infra_dir / "dependency_graph.json"
        if dep_file.exists():
            dep_data: dict = json.loads(dep_file.read_text(encoding="utf-8"))
            for edge in dep_data.get("edges", []):
                src = edge["from"]
                tgt = edge["to"]
                attrs = {k: v for k, v in edge.items() if k not in ("from", "to")}
                # Ensure both nodes exist even if missing from services.json
                if src not in instance._graph:
                    instance._graph.add_node(src, type="service")
                if tgt not in instance._graph:
                    instance._graph.add_node(tgt, type="service")
                instance._graph.add_edge(src, tgt, relation="depends_on", **attrs)

        instance._log.info(
            "graph_dependencies_loaded",
            n_edges=instance._graph.number_of_edges(),
        )

        # ── owners.json ───────────────────────────────────────────────
        owners_file = infra_dir / "owners.json"
        if owners_file.exists():
            owners_data: dict = json.loads(owners_file.read_text(encoding="utf-8"))
            # Handle both {"service_name": {"email": ..., "team": ...}}
            # and {"owners": [{"service": ..., "email": ...}]} formats
            owners_map: dict[str, dict] = {}
            if "owners" in owners_data and isinstance(owners_data["owners"], list):
                for item in owners_data["owners"]:
                    svc_name = item.get("service", "")
                    if svc_name:
                        owners_map[svc_name] = item
            else:
                owners_map = {k: v for k, v in owners_data.items() if isinstance(v, dict)}

            for svc_name, info in owners_map.items():
                email = info.get("email", info.get("oncall", "unknown@company.com"))
                team = info.get("team", "unknown")
                owner_node = f"owner:{email}"
                instance._graph.add_node(
                    owner_node,
                    type="owner",
                    email=email,
                    team=team,
                )
                if svc_name in instance._graph:
                    instance._graph.add_edge(svc_name, owner_node, relation="owned_by")

        # ── runbooks/*.md ─────────────────────────────────────────────
        runbooks_dir = root / "runbooks"
        if runbooks_dir.exists():
            for rb_file in runbooks_dir.glob("*.md"):
                rb_node = f"runbook:{rb_file.stem}"
                instance._graph.add_node(rb_node, type="runbook", path=str(rb_file))
                # Link runbook to services mentioned in the filename
                from src.rag.indexer import _RUNBOOK_SERVICE_MAP

                for key, services in _RUNBOOK_SERVICE_MAP.items():
                    if key in rb_file.stem:
                        for svc in services:
                            if svc in instance._graph:
                                instance._graph.add_edge(svc, rb_node, relation="documented_by")
                        break

        instance._log.info(
            "graph_build_complete",
            total_nodes=instance._graph.number_of_nodes(),
            total_edges=instance._graph.number_of_edges(),
        )
        return instance

    # ------------------------------------------------------------------
    # Blast radius analysis
    # ------------------------------------------------------------------

    def get_blast_radius(self, service: str, depth: int = 2) -> BlastRadiusReport:
        """BFS upstream from the failing service to find all impacted services.

        "Upstream" here means: which services DEPEND ON the given service?
        We compute this by reversing the dependency graph and doing BFS from
        the failing service. In the reversed graph, all reachable nodes are
        services that would be impacted.

        Args:
            service: Name of the failing service.
            depth:   Maximum number of hops to traverse.

        Returns:
            BlastRadiusReport with all affected services and paths.

        Raises:
            ValueError: If the service is not found in the graph.
        """
        if service not in self._graph:
            raise ValueError(
                f"Service '{service}' not found in knowledge graph. "
                f"Available: {self.list_services()}"
            )

        # Build a service-only subgraph (exclude runbook/owner nodes)
        service_nodes = [n for n, d in self._graph.nodes(data=True) if d.get("type") == "service"]
        G_services: nx.DiGraph = self._graph.subgraph(service_nodes).copy()

        # Reverse graph: edge A→B (A depends on B) becomes B→A (B impacts A)
        G_rev: nx.DiGraph = G_services.reverse(copy=True)

        # BFS from service in reversed graph → all services that depend on it
        lengths: dict[str, int] = nx.single_source_shortest_path_length(
            G_rev, service, cutoff=depth
        )
        affected = [node for node, dist in lengths.items() if node != service]

        # Find the shortest path in the ORIGINAL graph (for each affected service)
        critical_paths: list[list[str]] = []
        for node in affected:
            try:
                path = nx.shortest_path(G_services, node, service)
                critical_paths.append(path)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

        total_count = len(affected)
        risk_level = (
            "HIGH"
            if total_count >= 3
            else "MEDIUM"
            if total_count >= 2
            else "LOW"
            if total_count == 1
            else "NONE"
        )

        self._log.debug(
            "blast_radius_computed",
            service=service,
            depth=depth,
            affected=affected,
            risk_level=risk_level,
        )

        return BlastRadiusReport(
            service=service,
            affected_services=affected,
            critical_paths=critical_paths,
            total_count=total_count,
            depth_used=depth,
            risk_level=risk_level,
        )

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def get_runbooks_for_service(self, service: str) -> list[str]:
        """Return the names of all runbooks linked to a service.

        Args:
            service: Service name to look up.

        Returns:
            List of runbook node names (e.g. ['runbook:db-connection-pool-reset']).
        """
        if service not in self._graph:
            return []
        runbooks = [
            nbr
            for nbr in self._graph.successors(service)
            if self._graph.nodes[nbr].get("type") == "runbook"
        ]
        return runbooks

    def get_owner(self, service: str) -> str:
        """Return the on-call email for a service.

        Args:
            service: Service name to look up.

        Returns:
            On-call email string, or 'unknown@company.com' if not found.
        """
        if service not in self._graph:
            return "unknown@company.com"
        for nbr in self._graph.successors(service):
            if self._graph.nodes[nbr].get("type") == "owner":
                return self._graph.nodes[nbr].get("email", "unknown@company.com")
        return "unknown@company.com"

    def find_path(self, source: str, target: str) -> list[str]:
        """Find the shortest dependency path between two services.

        Args:
            source: Starting service name.
            target: Target service name.

        Returns:
            List of service names from source to target (inclusive).

        Raises:
            ValueError: If source or target are not in the graph.
            nx.NetworkXNoPath: If no path exists between source and target.
        """
        for node in (source, target):
            if node not in self._graph:
                raise ValueError(f"Service '{node}' not found in graph.")
        return nx.shortest_path(self._graph, source, target)

    def list_services(self) -> list[str]:
        """Return all service node names in the graph.

        Returns:
            Sorted list of service names.
        """
        return sorted(n for n, d in self._graph.nodes(data=True) if d.get("type") == "service")

    def get_node_attributes(self, service: str) -> dict[str, Any]:
        """Return all attributes for a service node.

        Args:
            service: Service name.

        Returns:
            Dict of node attributes, or empty dict if not found.
        """
        return dict(self._graph.nodes.get(service, {}))
