"""PII and secret redaction for captured content, applied before export.

Redaction happens at capture time, inside the process, so sensitive values
never reach an exporter, a collector or the trace store. A redactor is any
``str -> str`` function; it runs on each captured content attribute (prompts,
tool arguments and results, agent inputs and outputs, retrieval queries)
after JSON encoding. Built-in redactors replace matches with a marker that
contains no quote or backslash, so JSON values stay valid JSON.

    from agent_eval_gates.tracing import redaction
    redaction.enable("email", "card", "secret")   # or AEG_REDACT=email,card,secret
    redaction.add(lambda text: text.replace(internal_host, "[REDACTED:host]"))
"""

from __future__ import annotations

import re
from collections.abc import Callable

Redactor = Callable[[str], str]

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# International-ish phone numbers: +CC and 8-15 digits with common separators.
_PHONE = re.compile(
    r"(?<![\w+])\+?\d{1,3}[ .-]?(?:\(?\d{2,4}\)?[ .-]?){2,4}\d{2,4}(?!\w)"
)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,})\b"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{16,}"
)
_IPV4 = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)


def _luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return total % 10 == 0


def redact_email(text: str) -> str:
    return _EMAIL.sub("[REDACTED:email]", text)


def redact_phone(text: str) -> str:
    def sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group())
        return "[REDACTED:phone]" if 8 <= len(digits) <= 15 else match.group()

    return _PHONE.sub(sub, text)


def redact_card(text: str) -> str:
    def sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group())
        return "[REDACTED:card]" if _luhn_ok(digits) else match.group()

    return _CARD.sub(sub, text)


def redact_secret(text: str) -> str:
    return _SECRET.sub("[REDACTED:secret]", text)


def redact_ip(text: str) -> str:
    return _IPV4.sub("[REDACTED:ip]", text)


BUILT_IN: dict[str, Redactor] = {
    # Order matters: cards before phones (a card number looks like a phone).
    "secret": redact_secret,
    "email": redact_email,
    "card": redact_card,
    "phone": redact_phone,
    "ip": redact_ip,
}

_ACTIVE: list[Redactor] = []


def active() -> list[Redactor]:
    return _ACTIVE


def add(redactor: Redactor) -> None:
    """Add a custom redactor (runs after the built-ins enabled before it)."""
    _ACTIVE.append(redactor)


def enable(*names: str) -> None:
    """Turn on built-in redactors by name (unknown names raise)."""
    for name in names:
        name = name.strip().lower()
        if not name:
            continue
        if name not in BUILT_IN:
            raise ValueError(
                f"unknown redactor {name!r}; built-ins: {', '.join(BUILT_IN)}"
            )
        if BUILT_IN[name] not in _ACTIVE:
            _ACTIVE.append(BUILT_IN[name])
    _ACTIVE.sort(
        key=lambda r: list(BUILT_IN.values()).index(r) if r in BUILT_IN.values() else 99
    )


def clear() -> None:
    _ACTIVE.clear()


def apply(text: str) -> str:
    for redactor in _ACTIVE:
        text = redactor(text)
    return text
