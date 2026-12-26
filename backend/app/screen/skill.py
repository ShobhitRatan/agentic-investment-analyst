"""The owner's own screening skill, read from this computer each time a screen runs.

Its text is given to the local model as the instructions. It is never copied into this project, so an
edit to the skill changes the next screen, and the skill itself stays private.
"""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TECH_REFERENCES = ("rajaram-8-moats.md", "green-lead-edge-8.md", "scoring-matrix.md")


class SkillMissingError(RuntimeError):
    pass


def _table_names(text: str, heading: str) -> list[str]:
    """First column of the first table below a heading."""
    _, found, rest = text.partition(heading)
    rows = re.findall(r"^\|([^|\n]+)\|", rest.split("\n## ")[0].split("\n### ")[0], re.M) if found else []
    return [r.strip() for r in rows[1:] if not set(r.strip()) <= {"-", ":"}]


@dataclass(frozen=True)
class Skill:
    screen: str  # public-company-screen
    tech: str  # investment-tech-company-screen with its references
    durability: list[str]  # checks of the cyclical path, by the skill's own names
    quality: list[str]
    scorecard: Any  # the tech skill's own scoring script


def load_skill(root: Path) -> Skill:
    main, tech = root / "public-company-screen", root / "investment-tech-company-screen"
    script = tech / "scripts" / "build_scorecard.py"
    needed = [
        main / "SKILL.md",
        tech / "SKILL.md",
        script,
        *(tech / "references" / n for n in _TECH_REFERENCES),
    ]
    if missing := [str(p) for p in needed if not p.exists()]:
        raise SkillMissingError(f"skill files not found: {', '.join(missing)}")
    screen = needed[0].read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location("build_scorecard", script)
    assert spec is not None and spec.loader is not None
    scorecard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorecard)
    durability = _table_names(screen, "### Phase 2")
    quality = _table_names(screen, "### Phase 3")
    if len(durability) != 8 or len(quality) != 8:
        raise SkillMissingError("the tables of the cyclical path in public-company-screen could not be read")
    texts = [needed[1], *needed[3:]]
    return Skill(
        screen, "\n\n".join(p.read_text(encoding="utf-8") for p in texts), durability, quality, scorecard
    )
