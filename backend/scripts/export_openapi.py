"""Write the API's OpenAPI schema to backend/openapi.json (input for the frontend's generated types).

    python scripts/export_openapi.py
"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.main import create_app

OUT = Path(__file__).resolve().parent.parent / "openapi.json"

if __name__ == "__main__":
    schema = create_app(Settings(llm_provider="none")).openapi()
    OUT.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(schema['paths'])} paths)")
