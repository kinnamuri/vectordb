from pathlib import Path

from sqlalchemy import DDL, Engine, create_engine, event, inspect
from sqlalchemy.orm import Session, sessionmaker


def create_sqlite_engine(db_path: Path) -> Engine:
    """Create a SQLAlchemy Engine for a local SQLite file with WAL & FK support."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def create_sqlite_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a Session factory with expire_on_commit=False for SQLite stores."""
    return sessionmaker(bind=engine, expire_on_commit=False)


def ensure_sqlite_columns(engine: Engine, table_name: str, columns: dict[str, str]) -> None:
    """Safely add any missing columns to an existing SQLite table."""
    existing = {col["name"] for col in inspect(engine).get_columns(table_name)}
    missing = {name: ddl for name, ddl in columns.items() if name not in existing}
    if not missing:
        return
    with engine.begin() as conn:
        for col_name, ddl_type in missing.items():
            conn.execute(DDL(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {ddl_type}"))
