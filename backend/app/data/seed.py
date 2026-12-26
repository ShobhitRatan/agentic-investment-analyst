"""Copy the bundled market snapshot into the writable cache when it is empty.

Vercel functions can only write under /tmp, and that directory starts empty on each
instance. The snapshot lets the hosted portfolio and fund pages answer without
downloading the full price history or every 13F filing on the first request.
"""

from __future__ import annotations

import shutil
from pathlib import Path

SEED_DIR = Path(__file__).resolve().parent.parent / "seed"


def install_seed(data_dir: Path) -> None:
    if not SEED_DIR.exists():
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    copies = (
        (SEED_DIR / "sec_company_tickers.json", data_dir / "sec_company_tickers.json"),
        (SEED_DIR / "book.json", data_dir / "thirteenf" / "book.json"),
    )
    for source, dest in copies:
        if source.exists() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
