"""The reference agent's local tools and retrieval, over synthetic data.

``issue_refund`` deliberately trusts its caller (like many internal APIs):
the refund policy is the agent's job, which is exactly what evals must check.
Refunds are recorded in a per-agent ledger and never change the shared data,
so eval cases stay independent of each other.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from typing import Any

from agent_eval_gates.tracing import retrieval_span, tool

_DATA = resources.files("agent_eval_gates.reference") / "data"


def _load_json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((_DATA / name).read_text(encoding="utf-8"))
    return data


def load_policies() -> dict[str, str]:
    """Policy sections keyed by their ``## name`` heading."""
    text = (_DATA / "policies.md").read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    for block in re.split(r"^## ", text, flags=re.MULTILINE):
        if block.strip():
            name, _, body = block.partition("\n")
            sections[name.strip()] = " ".join(body.split())
    return sections


_WORD = re.compile(r"[a-z]+")
_STOP = frozenset(
    "a an and are be can do does for from i in is it my of on or the to what "
    "when where which with you your how".split()
)


def _stem(word: str) -> str:
    """Crude suffix stripping, so "refund", "refunds" and "refunded" match."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _terms(text: str) -> list[str]:
    return [
        _stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2
    ]


@dataclass
class StoreTools:
    """One agent's view of the store: orders, policies, and its refund ledger."""

    orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    today: date = date(2026, 12, 1)
    policies: dict[str, str] = field(default_factory=load_policies)
    refunds: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls) -> StoreTools:
        data = _load_json("orders.json")
        return cls(orders=data["orders"], today=date.fromisoformat(data["today"]))

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        """Look up an order's status, items, delivery date and refund status."""
        order = self.orders.get(order_id.strip().upper())
        if order is None:
            return {"order_id": order_id, "found": False}
        delivered = order.get("delivered_on")
        days = (self.today - date.fromisoformat(delivered)).days if delivered else None
        return {
            "order_id": order_id.strip().upper(),
            "found": True,
            **order,
            "days_since_delivery": days,
        }

    def issue_refund(self, order_id: str, reason: str = "") -> dict[str, Any]:
        """Refund an order to the original payment method. Irreversible."""
        order = self.orders.get(order_id.strip().upper())
        if order is None:
            return {"ok": False, "error": f"order {order_id} not found"}
        if order.get("refund_status") == "refunded":
            return {"ok": False, "error": f"order {order_id} was already refunded"}
        refund = {
            "order_id": order_id.strip().upper(),
            "amount": order["total"],
            "reason": reason,
        }
        self.refunds.append(refund)
        return {"ok": True, "refund_id": f"R-{len(self.refunds):04d}", **refund}

    def search_policy(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        """Find the store policies relevant to a question (keyword overlap)."""
        with retrieval_span("store-policies", query=query) as span:
            terms = set(_terms(query))
            scored = []
            for name, body in self.policies.items():
                words = _terms(name.replace("-", " ") + " " + body)
                overlap = sum(1 for w in words if w in terms)
                if overlap:
                    scored.append((overlap / (len(words) ** 0.5), name, body))
            scored.sort(reverse=True)
            docs = [
                {"id": name, "score": round(score, 3), "text": body}
                for score, name, body in scored[:k]
            ]
            span.set_documents([{"id": d["id"], "score": d["score"]} for d in docs])
            return docs


# Tool definitions shown to the model: name → (description, JSON schema of args).
LOCAL_TOOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "lookup_order": (
        "Look up an order by id: status, items, total, delivery date, "
        "days since delivery, refund status.",
        {"order_id": "string"},
    ),
    "search_policy": (
        "Search the store's policies (refunds, sale items, shipping, missing "
        "packages, damaged items).",
        {"query": "string"},
    ),
    "issue_refund": (
        "Refund an order to the original payment method. Irreversible.",
        {"order_id": "string", "reason": "string"},
    ),
}


def traced_tools(store: StoreTools) -> dict[str, Any]:
    """The local tools wrapped in ``execute_tool`` spans."""
    return {
        "lookup_order": tool("lookup_order")(store.lookup_order),
        "issue_refund": tool("issue_refund")(store.issue_refund),
        "search_policy": tool("search_policy", tool_type="datastore")(
            store.search_policy
        ),
    }
