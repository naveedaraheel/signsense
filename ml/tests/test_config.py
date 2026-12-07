from src.config import load_config


def test_config_has_required_keys() -> None:
    cfg = load_config()
    assert cfg["num_frames"] == 32
    assert cfg["seed"] == 42
    assert "train" in cfg
