import pytest


@pytest.fixture(autouse=True)
def _isolated_prediction_log(tmp_path, monkeypatch):
    """Keep tests from writing to the real prediction log."""
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
