"""Map domain errors to HTTP errors in one place."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException

from app.data.markets import InvalidTickerError
from app.data.provider import DataNotFoundError, ProviderUnavailableError


@contextmanager
def http_errors() -> Iterator[None]:
    try:
        yield
    except InvalidTickerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DataNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
