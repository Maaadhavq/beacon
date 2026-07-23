"""Phase 0 smoke test: the package imports and its defaults are local-only.

Deliberately asserts the local-first contract -- a fresh clone with no .env and
no Azure account must still be fully runnable. If this ever fails, someone has
made a cloud resource mandatory.
"""

from beacon.config import BASE_DIR, settings


def test_package_imports():
    assert settings.APP_NAME == "Beacon"


def test_defaults_require_no_cloud():
    assert settings.DATABASE_URL.startswith("sqlite:///")
    assert settings.uses_azure_blob is False
    assert settings.LOCAL_LAKE_ROOT.is_relative_to(BASE_DIR)
