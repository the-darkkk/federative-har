import pytest

from server import config


@pytest.fixture(autouse=True)
def isolated_v0_source(tmp_path, monkeypatch):
    """Keep tests independent of a local server/storage/pretrained_v0.bin.

    By default v0 starts from random init; tests that exercise the pretrained
    path override these settings explicitly.
    """
    monkeypatch.setattr(config, "PRETRAINED_WEIGHTS_PATH", tmp_path / "pretrained_v0.bin")
    monkeypatch.setattr(config, "AUTO_PRETRAIN", False)
