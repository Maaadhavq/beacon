"""Prove the Azure SQL connection works, the minute the server finishes provisioning.

    python scripts/smoke_azure_sql.py

Run this *first*, before any of the pipeline is pointed at Azure. The pymssql
driver choice is the single riskiest assumption in the deployment: it avoids the
msodbcsql18 apt stanza that pyodbc needs in the image, but it is the less common
choice for Azure SQL and the failure mode is a connection error, not a subtle
bug. Finding that out in ten seconds at the start of the evening is a different
problem from finding it out at midnight with the API half-written.

What it checks, in order of how annoying each is to discover later:

1. The driver loads and the URL parses.
2. The server accepts the connection -- so firewall, credentials, and TLS are all
   fine. (An Azure SQL server blocks every IP by default; if this hangs and then
   times out, the firewall rule is missing.)
3. Tables can be created, which exercises the column types against the real
   dialect rather than against SQLite.
4. A row round-trips.
5. How long the first query took, which on a serverless database that has
   auto-paused is a resume, not a query. Ten to sixty seconds here is normal and
   is worth seeing once so it is not mistaken for a hang in production.

Exits non-zero on failure so CI or a deploy script can gate on it.
"""

import sys
import time
from datetime import date
from pathlib import Path

# See scripts/seed_demo.py -- the repo root is not on sys.path for path-run scripts.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, func, select, text  # noqa: E402

from beacon.config import settings  # noqa: E402
from beacon.warehouse.database import Base  # noqa: E402
from beacon.warehouse.models import EtlLoadAudit  # noqa: E402


def _redact(url: str) -> str:
    """Never print a password, not even into a terminal nobody else can see."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    credentials, host = rest.rsplit("@", 1)
    user = credentials.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


def main() -> int:
    url = settings.DATABASE_URL
    print(f"\n  target    {_redact(url)}")

    if url.startswith("sqlite"):
        print(
            "\n  DATABASE_URL still points at SQLite, so there is nothing to smoke-test.\n"
            "  Set it to your Azure SQL server and run again:\n\n"
            "    $env:DATABASE_URL = "
            '"mssql+pymssql://USER:PASSWORD@SERVER.database.windows.net:1433/beacon"\n'
        )
        return 1

    try:
        import pymssql  # noqa: F401
    except ImportError:
        print("\n  FAIL  pymssql is not installed. Run: pip install -r requirements.txt\n")
        return 1

    engine = create_engine(url, pool_pre_ping=True)

    started = time.perf_counter()
    try:
        with engine.connect() as connection:
            version = connection.execute(text("SELECT @@VERSION")).scalar_one()
            database = connection.execute(text("SELECT DB_NAME()")).scalar_one()
        elapsed = time.perf_counter() - started
    except Exception as error:  # noqa: BLE001 -- this script exists to report failures
        elapsed = time.perf_counter() - started
        print(f"\n  FAIL  could not connect after {elapsed:.1f}s\n\n  {type(error).__name__}: {error}\n")
        print(
            "  Most likely causes, in order:\n"
            "    1. The server firewall has no rule for this IP. Azure SQL denies\n"
            "       everything by default -- add your client IP in the portal.\n"
            "    2. The database is resuming from auto-pause; wait and retry.\n"
            "    3. Wrong credentials, or the server name is missing\n"
            "       '.database.windows.net'.\n"
        )
        return 1

    print(f"  connected in {elapsed:.1f}s"
          f"{'   <-- likely an auto-pause resume, not a slow query' if elapsed > 5 else ''}")
    print(f"  database  {database}")
    print(f"  server    {version.splitlines()[0].strip()}")

    print("\n  creating tables...")
    Base.metadata.create_all(bind=engine)

    from sqlalchemy.orm import sessionmaker

    session = sessionmaker(bind=engine)()
    try:
        marker = f"smoke-test-{time.time():.0f}"
        session.add(
            EtlLoadAudit(
                source_key=marker,
                partition_dt=date.today(),
                status="success",
                rows_read=1,
                started_at=__import__("datetime").datetime.utcnow(),
            )
        )
        session.commit()

        found = session.execute(
            select(EtlLoadAudit).where(EtlLoadAudit.source_key == marker)
        ).scalar_one()
        print(f"  round trip  wrote and read audit_id={found.audit_id}")

        session.delete(found)
        session.commit()

        total = session.execute(select(func.count()).select_from(EtlLoadAudit)).scalar_one()
        print(f"  cleanup     removed; {total} audit rows remain")
    finally:
        session.close()

    print("\n  PASS  pymssql talks to Azure SQL. The driver bet holds.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
