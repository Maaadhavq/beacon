"""The landing zone: where raw Parquet lands before it is modelled.

This is the same adapter idea as the `ArchiveSink` in sales-etl-pipeline and
sensor-data-pipeline -- one interface, a local implementation for dev and tests,
a cloud implementation for prod, and callers that cannot tell which they were
handed. It differs in one respect: those sinks were write-only, because the job
that wrote the archive was the same job that had the data. Here the writer (the
generator) and the reader (the Function) are separate processes, so the
interface has to go both ways. Hence `LandingZone` rather than `Sink`.

The local implementation mirrors the Blob layout byte for byte, including the
container name as a path segment. That is deliberate: the same partition keys
are exercised in tests as in production, so a key-format bug cannot hide until
deployment.
"""

import io
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from beacon.config import settings

log = logging.getLogger("beacon.landing")


class LandingZone(ABC):
    """Read/write access to raw partitioned objects, keyed by string."""

    @abstractmethod
    def write_parquet(self, df: pd.DataFrame, key: str) -> str:
        """Persist a frame; returns the destination for logging."""

    @abstractmethod
    def read_parquet(self, key: str) -> pd.DataFrame: ...

    @abstractmethod
    def write_json(self, payload: dict, key: str) -> str: ...

    @abstractmethod
    def read_json(self, key: str) -> dict: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list: ...


class LocalLandingZone(LandingZone):
    """Dev and test zone: a directory tree mirroring the Blob container."""

    def __init__(self, root: Path, container: str = "raw"):
        self.base = Path(root) / container

    def _path(self, key: str) -> Path:
        return self.base / key

    def write_parquet(self, df: pd.DataFrame, key: str) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        log.info("landed %d rows -> %s", len(df), path)
        return str(path)

    def read_parquet(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self._path(key))

    def write_json(self, payload: dict, key: str) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return str(path)

    def read_json(self, key: str) -> dict:
        return json.loads(self._path(key).read_text(encoding="utf-8"))

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def list_keys(self, prefix: str = "") -> list:
        if not self.base.exists():
            return []
        keys = [
            p.relative_to(self.base).as_posix()
            for p in self.base.rglob("*")
            if p.is_file()
        ]
        return sorted(k for k in keys if k.startswith(prefix))


class AzureLandingZone(LandingZone):
    """Prod zone: Parquet in an Azure Blob Storage container.

    The SDK is imported inside `__init__` rather than at module scope so that
    dev machines, CI, and the test suite never need azure-storage-blob resolved
    or credentials present merely to import `beacon.landing`.
    """

    def __init__(self, connection_string: str, container: str = "raw"):
        from azure.storage.blob import BlobServiceClient

        service = BlobServiceClient.from_connection_string(connection_string)
        self.container = service.get_container_client(container)
        try:
            self.container.create_container()
            log.info("created container %s", container)
        except Exception:
            # Already exists, which is the normal case after the first run.
            pass

    def write_parquet(self, df: pd.DataFrame, key: str) -> str:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.container.upload_blob(name=key, data=buf.getvalue(), overwrite=True)
        dest = f"{self.container.container_name}/{key}"
        log.info("landed %d rows -> %s", len(df), dest)
        return dest

    def read_parquet(self, key: str) -> pd.DataFrame:
        blob = self.container.download_blob(key).readall()
        return pd.read_parquet(io.BytesIO(blob))

    def write_json(self, payload: dict, key: str) -> str:
        body = json.dumps(payload, indent=2, default=str).encode("utf-8")
        self.container.upload_blob(name=key, data=body, overwrite=True)
        return f"{self.container.container_name}/{key}"

    def read_json(self, key: str) -> dict:
        return json.loads(self.container.download_blob(key).readall())

    def exists(self, key: str) -> bool:
        return self.container.get_blob_client(key).exists()

    def list_keys(self, prefix: str = "") -> list:
        return sorted(b.name for b in self.container.list_blobs(name_starts_with=prefix))


def build_landing_zone(local_root=None) -> LandingZone:
    """Pick a zone from configuration. Local unless a connection string is set."""
    if settings.uses_azure_blob:
        return AzureLandingZone(settings.AZURE_STORAGE_CONNECTION_STRING, settings.BLOB_CONTAINER)
    return LocalLandingZone(local_root or settings.LOCAL_LAKE_ROOT, settings.BLOB_CONTAINER)
