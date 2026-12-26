import pytest


@pytest.fixture(autouse=True)
def isolated_api_journal(tmp_path, monkeypatch):
    """No test writes the prediction journal in the real logs/ folder."""
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "api_logs"))
