"""
src/tools/get_dependency_graph.py

Tool: get_dependency_graph  version: 1.0

Retrieves a subgraph of the service dependency graph up to N hops from
a given service node. Uses networkx DiGraph built from the synthetic
dependency_graph.json. Includes pre-computed blast radius estimates.

Read-only. No side effects. Permitted in all environments.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import structlog

from src.tools.tool_server import ExecutionContext, ToolDefinition

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOOL_NAME: str = "get_dependency_graph"
TOOL_VERSION: str = "1.0"

_GRAPH_FILE: Path = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "infra_metadata"
    / "dependency_graph.json"
)

# ---------------------------------------------------------------------------
# JSON Schemas
# ---------------------------------------------------------------------------
INPUT_SCHEMA: dict = {
    "type": "object",
    "required": ["service"],
    "properties": {
        "service": {
            "type": "string",
            "description": "The starting service node for graph traversal.",
        },
        "depth": {
            "type": "integer",
            "minimum": 1,
            "maximum": 3,
            "description": "Number of hops to traverse in both directions (default: 2).",
        },
    },
    "additionalProperties": False,
}

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "depth": {"type": "integer"},
        "nodes": {"type": "array", "items": {"type": "string"}},
        "edges": {"type": "array", "items": {"type": "object"}},
        "blast_radius_estimate": {"type": "integer"},
        "directly_affected": {"type": "array", "items": {"type": "string"}},
        "transitively_affected": {"type": "array", "items": {"type": "string"}},
    },
}


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


async def _handler(context: ExecutionContext, params: dict) -> dict:
    """Build and return a subgraph centred on the given service node.

    Performs BFS in both directions (successors + predecessors) up to
    `depth` hops, then returns all edges within the resulting node set.

    Uses pre-computed blast_radius_rules from the JSON file so the
    blast radius estimate is always authoritative (not re-derived from
    the subgraph, which could be incomplete at low depth values).

    Args:
        context: ExecutionContext (dry_run has no effect — read-only).
        params:  Validated dict: service, depth (optional, default 2).

    Returns:
        Dict with nodes, edges, and blast radius metadata.

    Raises:
        FileNotFoundError: If the service is not a node in the graph.
    """
    service: str = params["service"]
    depth: int = params.get("depth", 2)

    raw: dict = json.loads(_GRAPH_FILE.read_text(encoding="utf-8"))

    # Build a networkx DiGraph from the edges list
    G: nx.DiGraph = nx.DiGraph()
    for edge in raw["edges"]:
        u: str = edge["from"]
        v: str = edge["to"]
        attrs: dict = {k: val for k, val in edge.items() if k not in ("from", "to")}
        G.add_edge(u, v, **attrs)

    # Validate the service node exists
    if service not in G.nodes:
        all_nodes = sorted(G.nodes)
        raise FileNotFoundError(
            f"Service '{service}' is not a node in the dependency graph. Known nodes: {all_nodes}"
        )

    # BFS traversal — explore successors AND predecessors at each level
    visited: set[str] = {service}
    frontier: set[str] = {service}

    for _ in range(depth):
        next_frontier: set[str] = set()
        for node in frontier:
            next_frontier.update(G.successors(node))
            next_frontier.update(G.predecessors(node))
        new_nodes = next_frontier - visited
        visited.update(new_nodes)
        frontier = new_nodes
        if not frontier:
            break  # graph exhausted before depth is reached

    # Collect all edges whose both endpoints are in the subgraph
    subgraph_edges: list[dict] = []
    for u, v, data in G.edges(data=True):
        if u in visited and v in visited:
            subgraph_edges.append({"from": u, "to": v, **data})

    # Use pre-computed blast radius rules (authoritative)
    blast_rules: dict = raw.get("blast_radius_rules", {})
    svc_rules: dict = blast_rules.get(service, {})
    blast_radius: int = svc_rules.get("total_blast_radius", len(visited) - 1)
    directly_affected: list[str] = svc_rules.get("directly_affected", [])
    transitively_affected: list[str] = svc_rules.get("transitively_affected", [])

    logger.debug(
        "get_dependency_graph_complete",
        service=service,
        depth=depth,
        nodes=len(visited),
        edges=len(subgraph_edges),
        blast_radius=blast_radius,
    )

    return {
        "service": service,
        "depth": depth,
        "nodes": sorted(visited),
        "edges": subgraph_edges,
        "blast_radius_estimate": blast_radius,
        "directly_affected": directly_affected,
        "transitively_affected": transitively_affected,
        "note": blast_rules.get(service, {}).get("note", ""),
    }


# ---------------------------------------------------------------------------
# ToolDefinition
# ---------------------------------------------------------------------------
TOOL_DEFINITION = ToolDefinition(
    name=TOOL_NAME,
    version=TOOL_VERSION,
    description=(
        "Return a subgraph of the service dependency graph up to N hops from "
        "a given service. Uses pre-computed blast_radius_rules for authoritative "
        "impact estimates. Read-only: no side effects."
    ),
    input_schema=INPUT_SCHEMA,
    output_schema=OUTPUT_SCHEMA,
    handler=_handler,
    env_scope=["production", "staging", "dev"],
)
