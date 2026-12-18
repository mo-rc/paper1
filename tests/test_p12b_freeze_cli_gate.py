"""No P13 training from provisional P12b candidates (synthetic only)."""
import json

import pytest

from ub_rl import harness


def _config(provisional):
    return {"entry": "f0_r1", "seed": 0, "budget": 100,
            "checkpoints": [100], "budget_includes_eval": False,
            "eval_contexts": "val", "eval_repair": True,
            "network": {"hidden": [8], "lr": 0.001},
            "f0": {"batch_size": 4, "normalize_advantage": False},
            "provisional": provisional}


def test_provisional_p12b_cli_rejected_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "ROOT", tmp_path)
    folder = tmp_path / "configs" / "p12b"
    folder.mkdir(parents=True)
    candidate = folder / "f0_r1_seed0.json"
    candidate.write_text(json.dumps(_config(True)))
    with pytest.raises(SystemExit, match="P12b configuration is provisional"):
        harness.main([str(candidate)])
    assert not (tmp_path / "results").exists()


def test_gate_scoped_to_candidate_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "ROOT", tmp_path)
    folder = tmp_path / "configs" / "p12b"
    folder.mkdir(parents=True)
    candidate = folder / "f0_r1_seed0.json"
    candidate.write_text(json.dumps(_config(False)))
    ordinary = tmp_path / "configs" / "f0_r1.json"
    ordinary.write_text(json.dumps(_config(True)))
    # The gate is an approval check, not an authorization to run a test.
    assert harness.load_config(candidate).provisional is False
    assert harness.load_config(ordinary).provisional is True


@pytest.mark.parametrize('location,provisional,budget', [
    ('configs/p12b/seed.json', False, 100),
    ('configs/p12b/nested/seed.json', True, 100),
    ('elsewhere/seed.json', False, 100),
    ('elsewhere/seed.json', True, 200000),
])
def test_release_cannot_be_bypassed_by_flag_or_path(tmp_path, monkeypatch, location, provisional, budget):
    monkeypatch.setattr(harness, 'ROOT', tmp_path)
    path = tmp_path / location
    path.parent.mkdir(parents=True)
    config = _config(provisional)
    config['budget'] = budget
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit, match='P12b configuration is provisional|P13 release blocked'):
        harness.main([str(path), '--seed', '9'])
    assert not (tmp_path / 'results').exists()
