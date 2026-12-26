"""Copy the newest saved screen of every company from this computer to the live site's database.

./scripts/live-reports.sh screens
"""

from __future__ import annotations

import logging

from app.config import Settings, get_settings
from app.screen.store import ScreenStore

log = logging.getLogger(__name__)


def publish(settings: Settings) -> int:
    """Screens copied. Ones that are already there are left alone."""
    local = ScreenStore(settings.model_copy(update={"paper_database_url": None, "database_url": None}))
    try:
        symbols = [r["symbol"] for r in local.db.query("SELECT DISTINCT symbol FROM screens")]
        found = local.latest(symbols)
    finally:
        local.close()
    live = ScreenStore(settings)
    try:
        for screen in found.values():
            live.save(screen)
    finally:
        live.close()
    return len(found)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    if not settings.paper_database_url:
        raise SystemExit("PAPER_DATABASE_URL is not set. Use ./scripts/live-reports.sh screens")
    try:
        log.info("copied %d screens", publish(settings))
    except Exception as exc:  # the address in a connection error must not be printed
        raise SystemExit(
            f"Not copied ({type(exc).__name__}). The live database needs the screens table, which the site "
            "creates once it runs this version, and this login needs SELECT and INSERT on it."
        ) from None


if __name__ == "__main__":
    main()
