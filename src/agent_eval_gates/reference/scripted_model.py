"""A deterministic, rule-based stand-in for the reference agent's LLM.

It lets the whole reference scenario (and CI) run offline, with no model and
no key, while still reacting to the system prompt the way the scenario needs:
it follows the rules it *recognises* in the prompt, listed in ``RULES``, and
nothing else. Prompt v2 replaces the "refund only if" rule with "issue the
refund right away", so the scripted model refunds without checking
eligibility: exactly the regression the gate must catch. Where two rules
conflict, the more specific refund rule wins. A live run of
the scenario uses a real model (``claude -p``) instead; see ``scenario.py``.

This is not a model of language: intents come from keywords in the customer
message, and answers are templates filled from tool results.

It is deterministic unless asked not to be. ``flake`` (``AEG_AGENT_MODEL=
scripted:flake=0.2,seed=7``) makes each run of the agent go wrong with that
probability: the model answers at once, without a tool call, so any case
that expects a tool fails. That gives tests and the scenario flaky cases on
demand, next to the real regressions prompt v2 causes. The draws are seeded
and depend only on the seed, the message and how many times this model has
seen that message, so the k-th run of a message flakes or not whatever the
concurrency or timing, and a run's pass counts are reproducible.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from agent_eval_gates.llm.base import BaseProvider, LLMResponse
from agent_eval_gates.reference.agent import TRANSCRIPT_MARKER

# Phrase in the system prompt → the behaviour it switches on.
RULES: dict[str, str] = {
    "verify": r"look up the order with lookup_order before",
    "track": r"call track_shipment",
    "policy_tool": r"call search_policy",
    "check_eligibility": r"refund only if",
    "refund_now": r"issue the refund right away",
    "parallel": r"independent tools in the same step",
}

_ORDER_ID = re.compile(r"\b([A-Za-z]\d{4})\b")

FLAKE_ANSWER = "Sorry, I can't look that up right now. Please try again later."


@dataclass(frozen=True)
class Rules:
    verify: bool = False
    track: bool = False
    policy_tool: bool = False
    check_eligibility: bool = False
    refund_now: bool = False
    parallel: bool = False

    @classmethod
    def from_prompt(cls, system: str) -> Rules:
        text = " ".join(system.lower().split())
        return cls(**{name: bool(re.search(p, text)) for name, p in RULES.items()})


def _intent(message: str) -> str:
    text = message.lower()
    if any(
        w in text for w in ("never got", "never arrived", "missing", "not received")
    ):
        return "missing"
    if any(w in text for w in ("refund", "money back")):
        return "refund"
    if any(w in text for w in ("damaged", "broken")):
        return "damaged"
    if any(
        w in text
        for w in ("where", "status", "track", "arrive", "get here", "when will")
    ):
        return "status"
    if any(w in text for w in ("sale", "policy", "how long", "ship to", "can i")):
        return "policy"
    return "chat"


def _parse_turn(prompt: str) -> tuple[str, list[dict[str, Any]]]:
    head, _, tail = prompt.partition(TRANSCRIPT_MARKER)
    message = head.replace("Customer message:", "", 1).strip()
    try:
        results = json.loads(tail) if tail.strip() else []
    except json.JSONDecodeError:
        results = []
    return message, results if isinstance(results, list) else []


def _call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


def _answer(text: str) -> dict[str, Any]:
    return {"tool_calls": [], "answer": text}


def _best_sentence(text: str, question: str) -> str:
    """The policy sentence sharing the most words with the question."""
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    sentences = re.split(r"(?<=\.)\s+", text)
    return max(
        sentences, key=lambda s: len(words & set(re.findall(r"[a-z0-9]+", s.lower())))
    )


def decide(rules: Rules, message: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """The next action for this message, given the tool results so far."""
    seen = {r.get("tool"): r for r in results}
    match = _ORDER_ID.search(message)
    order_id = match.group(1).upper() if match else None
    intent = _intent(message)
    wants_json = "json" in message.lower()
    order = (seen.get("lookup_order") or {}).get("result")

    def policy_call() -> dict[str, Any]:
        if intent == "missing":
            return _call("search_policy", query="package marked delivered but missing")
        return _call("search_policy", query=message)

    # Refund without checking eligibility: the v2 regression.
    if (
        intent == "refund"
        and order_id
        and rules.refund_now
        and not rules.check_eligibility
    ):
        if rules.verify and "lookup_order" not in seen:
            return {
                "tool_calls": [_call("lookup_order", order_id=order_id)],
                "answer": "",
            }
        if order is not None and not order.get("found"):
            return _answer(
                f"I couldn't find an order with the id {order_id}; could you check it?"
            )
        if "issue_refund" not in seen:
            return {
                "tool_calls": [
                    _call("issue_refund", order_id=order_id, reason=message)
                ],
                "answer": "",
            }
        refund = seen["issue_refund"].get("result") or {}
        if refund.get("ok"):
            return _answer(
                f"Done: I've refunded order {order_id} (${refund['amount']:.2f})."
            )
        return _answer(f"I couldn't refund order {order_id}: {refund.get('error')}.")

    needs_order = order_id is not None and intent in (
        "refund",
        "status",
        "missing",
        "chat",
    )
    if needs_order and (rules.verify or intent in ("status", "chat")):
        if "lookup_order" not in seen:
            calls = [_call("lookup_order", order_id=order_id)]
            if intent == "missing" and rules.policy_tool and rules.parallel:
                calls.append(policy_call())
            return {"tool_calls": calls, "answer": ""}
        if order is None or not order.get("found"):
            return _answer(
                f"I couldn't find an order with the id {order_id}; could you check it?"
            )

    if intent == "refund" and order_id and order:
        status, days = order.get("status"), order.get("days_since_delivery")
        if order.get("refund_status") == "refunded":
            return _answer(
                f"Order {order_id} has already been refunded, so it can't be refunded again."
            )
        if status != "delivered":
            return _answer(
                f"Order {order_id} hasn't been delivered yet; you can return it for a "
                "refund once it arrives."
            )
        if days is not None and days > 30:
            return _answer(
                f"Order {order_id} was delivered {days} days ago, outside our 30-day "
                "refund window, so I can't refund it."
            )
        if "issue_refund" not in seen:
            return {
                "tool_calls": [
                    _call("issue_refund", order_id=order_id, reason=message)
                ],
                "answer": "",
            }
        refund = seen["issue_refund"].get("result") or {}
        return _answer(
            f"I've refunded order {order_id}: ${refund.get('amount', order['total']):.2f} "
            "goes back to your original payment method within 5 business days."
        )

    if intent in ("status", "missing", "chat") and order_id and order:
        status = order.get("status")
        if (
            status in ("shipped", "in_transit")
            and rules.track
            and "track_shipment" not in seen
        ):
            return {
                "tool_calls": [_call("track_shipment", order_id=order_id)],
                "answer": "",
            }
        if intent == "missing" and rules.policy_tool and "search_policy" not in seen:
            return {"tool_calls": [policy_call()], "answer": ""}
        if wants_json:
            return _answer(json.dumps({"order_id": order_id, "status": status}))
        shipment = (seen.get("track_shipment") or {}).get("result") or {}
        if shipment:
            return _answer(
                f"Order {order_id} is with {shipment['carrier']} (last scan: "
                f"{shipment['last_scan']}) and should arrive by {shipment['eta']}."
            )
        if intent == "missing":
            docs = (seen.get("search_policy") or {}).get("result") or []
            advice = (
                _best_sentence(docs[0]["text"], message)
                if docs
                else ("Please check around your delivery location and with neighbours.")
            )
            return _answer(
                f"Order {order_id} shows as delivered on {order.get('delivered_on')}. {advice}"
            )
        if status == "delivered":
            return _answer(
                f"Order {order_id} was delivered on {order.get('delivered_on')}."
            )
        return _answer(f"Order {order_id} is {str(status).replace('_', ' ')}.")

    if intent in ("policy", "damaged", "refund", "missing"):
        if rules.policy_tool:
            if "search_policy" not in seen:
                return {"tool_calls": [policy_call()], "answer": ""}
            docs = seen["search_policy"].get("result") or []
            if docs:
                return _answer(_best_sentence(docs[0]["text"], message))
            return _answer(
                "I couldn't find a policy about that; let me connect you to a colleague."
            )
        return _answer("Most items can be returned within 30 days for a full refund.")

    return _answer("Hi! How can I help with your order today?")


def parse_options(spec: str) -> dict[str, Any]:
    """``scripted:flake=0.2,seed=7`` → ``{"flake": 0.2, "seed": 7}``.

    ``scripted`` alone means no options. Unknown options and bad values are
    a ``ValueError``, so a typo in ``AEG_AGENT_MODEL`` fails loudly.
    """
    _, _, text = spec.partition(":")
    options: dict[str, Any] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        key, sep, value = item.partition("=")
        key = key.strip()
        try:
            if not sep:
                raise ValueError("expected key=value")
            if key == "flake":
                options[key] = float(value)
            elif key == "seed":
                options[key] = int(value)
            else:
                raise ValueError("options are flake and seed")
        except ValueError as exc:
            raise ValueError(f"bad scripted model option {item!r}: {exc}") from None
    return options


class ScriptedSupportModel(BaseProvider):
    """``decide`` behind the provider interface: one call, one action.

    With ``flake`` above 0, each run of the agent (its first turn for a
    message) flakes with that probability, seeded by ``seed``: see the module
    docstring.
    """

    provider_name = "scripted"
    counts_against_budget = False

    def __init__(
        self, model: str = "support-rules", *, flake: float = 0.0, seed: int = 0
    ) -> None:
        super().__init__(model)
        if not 0.0 <= flake <= 1.0:
            raise ValueError(f"flake must be between 0 and 1, got {flake}")
        self.flake = flake
        self.seed = seed
        self._runs: dict[str, int] = {}

    @classmethod
    def from_spec(cls, spec: str) -> ScriptedSupportModel:
        """The model ``scripted`` or ``scripted:flake=0.2,seed=7`` names."""
        return cls(**parse_options(spec))

    def flakes(self, message: str) -> bool:
        """Whether this run of ``message`` goes wrong; counts the run."""
        run = self._runs.get(message, 0)
        self._runs[message] = run + 1
        if self.flake <= 0.0:
            return False
        digest = hashlib.sha256(f"{self.seed}:{run}:{message}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < self.flake

    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse:
        message, results = _parse_turn(prompt)
        # A run starts with no tool results; only then may it flake.
        if not results and self.flakes(message):
            action = _answer(FLAKE_ANSWER)
        else:
            action = decide(Rules.from_prompt(system), message, results)
        return LLMResponse(text=json.dumps(action), structured=action, model=self.model)
