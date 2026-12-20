import asyncio
from unittest.mock import AsyncMock

from app.services.background_indexer import background_indexer
from app.services.document_service import ReindexReport


async def test_keeps_running_after_an_error_and_stops_on_exit() -> None:
    third_pass = asyncio.Event()
    documents = AsyncMock()

    async def retry() -> ReindexReport:
        if documents.retry_unindexed.await_count == 1:
            raise RuntimeError("database down")
        if documents.retry_unindexed.await_count == 3:
            third_pass.set()
        return ReindexReport()

    documents.retry_unindexed.side_effect = retry
    async with background_indexer(documents, 0.01), asyncio.timeout(5):
        await third_pass.wait()
    stopped_at = documents.retry_unindexed.await_count
    await asyncio.sleep(0.05)
    assert documents.retry_unindexed.await_count == stopped_at


async def test_zero_interval_disables_it() -> None:
    documents = AsyncMock()
    async with background_indexer(documents, 0):
        await asyncio.sleep(0.01)
    documents.retry_unindexed.assert_not_awaited()
