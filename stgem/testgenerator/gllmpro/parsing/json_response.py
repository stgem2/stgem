"""Normalize JSON response wrappers without changing the JSON payload."""

import re


_JSON_FENCE = re.compile(
    r"(?P<fence>`{3,}|~{3,})(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n(?P=fence)",
    flags=re.IGNORECASE | re.DOTALL,
)


def normalize_json_response(payload: str) -> str:
    """Remove surrounding whitespace and a complete JSON Markdown fence.

    Objects, arrays, string escapes, and JSON validity are left untouched.
    Callers must still parse the returned text with ``json.loads`` and validate
    the resulting candidate separately.
    """
    stripped = payload.strip()
    fenced = _JSON_FENCE.fullmatch(stripped)
    return fenced.group("body").strip() if fenced else stripped
