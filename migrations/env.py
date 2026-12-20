import asyncio

from alembic import context
from sqlalchemy import Connection

from app.config import Settings, get_settings
from app.db.models import Base
from app.db.session import create_engine


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_with_engine(settings: Settings) -> None:
    engine = create_engine(settings)
    async with engine.connect() as connection:
        await connection.run_sync(run_migrations)
    await engine.dispose()


# Tests pass their own settings; the command line uses the environment.
asyncio.run(run_with_engine(context.config.attributes.get("settings") or get_settings()))
