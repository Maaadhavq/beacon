"""Runtime configuration.

Everything environment-specific lives here so no connection string is ever
inlined at a call site. The defaults are all *local*: Beacon runs end to end --
generate, land, load, read out -- with no Azure account and no environment
variables at all. Pointing it at Azure is a matter of setting three variables,
not changing code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Repo root: .../beacon
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    """Settings with local-first defaults, overridable by environment."""

    APP_NAME: str = "Beacon"
    APP_VERSION: str = "0.1.0"
    APP_DESCRIPTION: str = (
        "Product experimentation platform. Ingests event telemetry into a "
        "star-schema warehouse and serves statistically rigorous A/B test "
        "readouts: SRM detection, CUPED variance reduction, sequential-testing "
        "guardrails, and Benjamini-Hochberg correction."
    )

    # --- Warehouse -------------------------------------------------------
    # SQLite locally so the whole pipeline runs with no cloud dependency.
    # In Azure: mssql+pymssql://user:pass@srv.database.windows.net:1433/beacon
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'beacon.db'}")
    SQL_ECHO: bool = os.getenv("SQL_ECHO", "False").lower() in ("true", "1", "yes")

    # --- Landing zone ----------------------------------------------------
    # When AZURE_STORAGE_CONNECTION_STRING is unset the landing zone is a local
    # directory that mirrors the Blob layout exactly, so the same partition keys
    # are exercised in dev and in prod.
    AZURE_STORAGE_CONNECTION_STRING: str = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
    BLOB_CONTAINER: str = os.getenv("BLOB_CONTAINER", "raw")
    LOCAL_LAKE_ROOT: Path = Path(os.getenv("LOCAL_LAKE_ROOT", str(BASE_DIR / "data" / "lake")))

    # --- Data quality ----------------------------------------------------
    # A load that rejects more than this fraction of its rows is treated as a
    # broken upstream rather than a dirty batch, and fails loudly.
    DQ_REJECT_THRESHOLD: float = float(os.getenv("DQ_REJECT_THRESHOLD", "0.02"))

    # --- API -------------------------------------------------------------
    # Readouts are recomputed on load, not per request. This TTL keeps demo
    # traffic from repeatedly waking an auto-paused Azure SQL serverless
    # database -- see docs/COSTS.md for why that matters more than it sounds.
    READOUT_CACHE_TTL_SECONDS: int = int(os.getenv("READOUT_CACHE_TTL_SECONDS", "300"))

    # --- Observability ---------------------------------------------------
    APPLICATIONINSIGHTS_CONNECTION_STRING: str = os.getenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING", ""
    )
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.lower() == "production"

    @property
    def uses_azure_blob(self) -> bool:
        return bool(self.AZURE_STORAGE_CONNECTION_STRING)


settings = Settings()
