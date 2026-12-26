"""Short, readable company names for charts and answers."""

from __future__ import annotations

import re

_SHARE_TYPE = re.compile(
    r"(-| )(sp(on)?s? )?adr\b.*$|-ny reg shs$| - class [a-z]$|"
    r"/.*$|-(class |cl )?[a-z]( shares)?$| - [a-z]$",
    re.IGNORECASE,
)
_LEGAL = re.compile(
    r",? (inc|incorporated|corp|corporation|co|company|ltd|limited|plc|hldgs|nv|sa|se)\.?$", re.IGNORECASE
)


def readable(name: str) -> str:
    """'TAIWAN SEMICONDUCTOR-SP ADR' -> 'Taiwan Semiconductor', 'Alphabet Inc. (Class A)' -> 'Alphabet A'."""
    share_class = ""
    if found := re.search(r" \(Class ([A-Z])\)$", name):
        share_class, name = f" {found[1]}", name[: found.start()]
    name = name.replace(" (The)", "")
    short = _SHARE_TYPE.sub("", name.strip()).strip()
    while (cut := _LEGAL.sub("", short).strip(" ,&")) != short and cut:
        short = cut
    if short.isupper():
        short = " ".join(
            w if len(w) <= 2 and not re.search("[AEIOUY]", w) else w.capitalize() for w in short.split()
        )
    return short + share_class
