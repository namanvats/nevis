"""Retries unindexed documents inside the API process, e.g. after a model provider outage."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from app.services.document_service import DocumentService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def background_indexer(
    documents: DocumentService, interval_seconds: float
) -> AsyncIterator[None]:
    """Run the retry loop for as long as the context is open. An interval of 0 disables it."""
    if not interval_seconds:
        yield
        return
    task = asyncio.create_task(_retry_forever(documents, interval_seconds))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _retry_forever(documents: DocumentService, interval_seconds: float) -> None:
    while True:
        try:
            report = await documents.retry_unindexed()
            if report.indexed or report.failed:
                logger.info(
                    "Background indexing: %d indexed, %d failed", report.indexed, report.failed
                )
        except Exception:  # e.g. the database is restarting: the loop must survive and retry
            logger.exception("Background indexing pass failed")
        await asyncio.sleep(interval_seconds)
