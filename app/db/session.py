from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings

SessionFactory = async_sessionmaker[AsyncSession]


def create_engine(settings: Settings) -> AsyncEngine:
    # pool_pre_ping replaces connections that died while idle, e.g. after a database restart.
    return create_async_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> SessionFactory:
    # Objects stay readable after commit, so services can return them once the session is closed.
    return async_sessionmaker(engine, expire_on_commit=False)
