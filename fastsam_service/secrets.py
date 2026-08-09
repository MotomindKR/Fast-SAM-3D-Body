from __future__ import annotations

import re

_URI_CREDENTIALS = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/@\s]+@")
_QUERY_SECRET = re.compile(
    r"([?&](?:access_token|api_key|auth|key|password|secret|token)=)[^&\s]+",
    re.IGNORECASE,
)
_PROPERTY_SECRET = re.compile(
    r"\b(password|passphrase|proxy-pw|secret|token|user-pw)=([^\s]+)",
    re.IGNORECASE,
)


def redact_secrets(value: str) -> str:
    value = _URI_CREDENTIALS.sub(r"\1<redacted>@", value)
    value = _QUERY_SECRET.sub(r"\1<redacted>", value)
    return _PROPERTY_SECRET.sub(r"\1=<redacted>", value)
