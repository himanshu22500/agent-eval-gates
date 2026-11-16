"""The shipping MCP server: carrier tracking, served over stdio.

Run by the reference agent as a separate process (``python -m
agent_eval_gates.reference.shipping_server``). Its spans go to the same trace
store as the agent's (``AEG_TRACE_STORE``), and the trace context arrives in
each request's ``_meta``, so its work appears inside the agent's trace.
"""

from __future__ import annotations

import json
from importlib import resources

from mcp.server.mcpserver import MCPServer

from agent_eval_gates.tracing.mcp import serve_stdio

SERVER_NAME = "shipping"

_SHIPMENTS: dict[str, dict[str, str]] = json.loads(
    (
        resources.files("agent_eval_gates.reference") / "data" / "shipments.json"
    ).read_text(encoding="utf-8")
)

server = MCPServer(SERVER_NAME, instructions="Carrier tracking for store orders.")


@server.tool()
def track_shipment(order_id: str) -> dict[str, str]:
    """Carrier tracking for an order: carrier, status, last scan, ETA."""
    shipment = _SHIPMENTS.get(order_id.strip().upper())
    if shipment is None:
        raise ValueError(f"no shipment found for order {order_id}")
    return {"order_id": order_id.strip().upper(), **shipment}


def main() -> None:
    serve_stdio(server, service_name="shipping-mcp", server_name=SERVER_NAME)


if __name__ == "__main__":
    main()
