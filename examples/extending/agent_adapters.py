"""The three shapes ``aeg eval run --agent`` accepts.

``--agent`` names an object as ``package.module:attr`` or
``path/to/file.py:attr`` (``attr`` may be dotted). The runner calls it once
per case with the case's ``input`` and scores what it returns:

1. a plain callable, ``answer(input) -> output``: run on a worker thread with
   the case's trace context, so its spans join the case's trace;
2. an async callable, ``async answer(input) -> output``: awaited on the
   runner's event loop;
3. an async context manager whose ``__aenter__`` returns one of the above:
   entered once before the first case and exited after the last, for agents
   that hold a resource for the whole run (here, an MCP client session).

A ``version`` attribute (on the callable, or on the context manager) is the
agent version recorded in the report and the key of ``--cache``.

    aeg eval run --dataset support.yaml --agent examples/extending/agent_adapters.py:answer
    aeg eval run --dataset support.yaml --agent examples/extending/agent_adapters.py:session
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.server.mcpserver import MCPServer

from agent_eval_gates.tracing import agent, tool
from agent_eval_gates.tracing.mcp import (
    TracedMCPClient,
    instrument_server,
    result_value,
)

ORDERS = {"A1": "shipped", "B2": "pending"}


@tool()
def lookup_order(order_id: str) -> dict[str, str]:
    """Look up an order."""
    return {"order_id": order_id, "status": ORDERS.get(order_id, "unknown")}


# 1. A plain callable. ---------------------------------------------------------- #


@agent("support")
def answer(question: dict[str, Any]) -> str:
    order = lookup_order(question["order_id"])
    return f"Order {order['order_id']} is {order['status']}."


answer.version = "support-v1"  # type: ignore[attr-defined]


# 2. An async callable. ----------------------------------------------------------- #


@agent("support")
async def answer_async(question: dict[str, Any]) -> str:
    order = lookup_order(question["order_id"])
    return f"Order {order['order_id']} is {order['status']}."


# 3. An async context manager holding an MCP session. ----------------------------- #


def make_orders_server() -> MCPServer:
    server = MCPServer("orders")

    @server.tool()
    def lookup_order(order_id: str) -> dict[str, str]:
        """Look up an order."""
        return {"order_id": order_id, "status": ORDERS.get(order_id, "unknown")}

    return instrument_server(server)


class OrdersSession:
    """Connects to the orders MCP server once per eval run.

    ``server`` is anything ``mcp.Client`` accepts: an in-process server (the
    default here) or ``StdioServerParameters`` for a server in another process
    (that process calls ``serve_stdio``; pass ``AEG_TRACE_STORE`` in its
    ``env`` so both sides write one trace).
    """

    version = "support-mcp-v1"

    def __init__(self, server: Any = None) -> None:
        self.server = server
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> Any:
        self._stack = AsyncExitStack()
        client = await self._stack.enter_async_context(
            Client(self.server if self.server is not None else make_orders_server())
        )
        orders = TracedMCPClient(client, server_name="orders")

        @agent("support")
        async def run(question: dict[str, Any]) -> str:
            result = await orders.call_tool(
                "lookup_order", {"order_id": question["order_id"]}
            )
            order = result_value(result)
            return f"Order {order['order_id']} is {order['status']}."

        return run

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None


session = OrdersSession()
