"""Bring Qdrant in line with PostgreSQL, the source of truth.

Without flags, retries documents whose indexing or summary is missing.
"""

import argparse
import asyncio
import logging
import sys

from app.config import get_settings
from app.logging import configure_logging
from app.services.container import open_services

logger = logging.getLogger(__name__)


async def reindex(*, everything: bool, recreate: bool) -> bool:
    async with open_services(get_settings(), recreate_index=recreate) as services:
        report = await services.documents.reindex(everything=everything or recreate)
    logger.info("Reindex finished: %d indexed, %d failed", report.indexed, report.failed)
    return report.failed == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="re-embed every document, e.g. after a model change"
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="drop the collection first (needed when EMBEDDING_DIMENSIONS changes); implies --all",
    )
    args = parser.parse_args()
    configure_logging(get_settings().log_level)
    succeeded = asyncio.run(reindex(everything=args.all, recreate=args.recreate))
    sys.exit(not succeeded)


if __name__ == "__main__":
    main()
