import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_p12b_freeze.py"
_SPEC = importlib.util.spec_from_file_location("prepare_p12b_freeze", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
build_configs = _MODULE.build_configs


def test_config_matrix_uses_selected_slots_trigger_and_freeze_constants():
    manifest = {"selection": {}, "runs": {}}
    for entry in ("f0_r1", "f1_r1", "f2_r3"):
        runid = f"tune/{entry}/cfg01"
        hpkey = entry.split("_")[0]
        manifest["selection"][entry] = {"selected_config_id": runid, "selected_slot": 1}
        manifest["runs"][runid] = {"slot": 1, "config": {
            "network": {"hidden": [8], "lr": .001},
            hpkey: ({"batch_size": 2} if entry == "f0_r1" else
                   {"beta": 50, "batch_size": 2} if entry == "f2_r3" else
                   {"beta_anneal_steps": 3000, "n": 2})}}
    trigger = {"run_rc": True, "selected_f1_config_id": "tune/f1_r1/cfg01", "selected_f1_slot": 1}
    entries = build_configs(manifest, trigger)
    assert [r[0] for r in entries] == ["f0_r1", "f1_r1", "f2_r3", "f1_rc"]
    rc = entries[-1][1]
    assert rc["rc"] == {"lambda_init": 1.0, "eta": .01, "cadence": 100}


def test_trigger_false_omits_rc_from_run_matrix():
    manifest = {"selection": {}, "runs": {}}
    for entry in ("f0_r1", "f1_r1", "f2_r3"):
        rid = f"tune/{entry}/cfg01"
        manifest["selection"][entry] = {"selected_config_id": rid, "selected_slot": 1}
        manifest["runs"][rid] = {"slot": 1, "config": {"network": {}, entry.split("_")[0]: {}}}
    assert len(build_configs(manifest, {"run_rc": False})) == 3


def test_rc_trigger_must_match_selected_f1_config():
    manifest = {"selection": {}, "runs": {}}
    for entry in ("f0_r1", "f1_r1", "f2_r3"):
        run_id = f"tune/{entry}/cfg01"
        manifest["selection"][entry] = {"selected_config_id": run_id, "selected_slot": 1}
        manifest["runs"][run_id] = {"slot": 1, "config": {
            "network": {"hidden": [8], "lr": 0.001}, entry.split("_")[0]: {}}}
    manifest["runs"]["tune/f1_r1/cfg02"] = {"slot": 1, "config": {
        "network": {"hidden": [8], "lr": 0.001}, "f1": {}}}
    import pytest
    with pytest.raises(ValueError, match="disagrees with the selected F1 run"):
        build_configs(manifest, {"run_rc": True,
                                "selected_f1_config_id": "tune/f1_r1/cfg02",
                                "selected_f1_slot": 1})


def test_generated_ledger_matches_actual_deployed_hyperparameters(tmp_path):
    """Synthetic fixtures; never read experiment/test outcomes."""
    import csv
    import hashlib
    import json
    prepare = _MODULE.prepare
    manifest = {"selection": {}, "runs": {}}
    for entry in ("f0_r1", "f1_r1", "f2_r3"):
        rid = f"tune/{entry}/cfg01"
        key = entry.split("_")[0]
        hp = {"network": {"hidden": [8], "lr": 0.001},
              key: ({"beta_anneal_steps": 3000, "n": 2} if key == "f1"
                    else {"batch_size": 8})}
        manifest["selection"][entry] = {"selected_config_id": rid, "selected_slot": 1}
        manifest["runs"][rid] = {"slot": 1, "config": hp}
    data = tmp_path / "results/p12a"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps(manifest))
    (data / "trigger.json").write_text(json.dumps({"run_rc": True,
             "selected_f1_config_id": "tune/f1_r1/cfg01", "selected_f1_slot": 1}))
    ledger_path = prepare(tmp_path)
    rows = list(csv.DictReader(ledger_path.open()))
    assert len(rows) == 40
    assert {r["entry"] for r in rows} == {"f0_r1", "f1_r1", "f2_r3", "f1_rc"}
    for row in rows:
        run = json.loads((tmp_path / row["config_path"]).read_text())
        actual_hparams = json.loads(row["hyperparameters_json"])
        assert all(run[k] == v for k, v in actual_hparams.items())
        source_hparams = json.loads(row["source_hyperparameters_json"])
        for column, text_value in (("hyperparameters_sha256", row["hyperparameters_json"]),
                                   ("source_hyperparameters_sha256", row["source_hyperparameters_json"])):
            assert row[column] == hashlib.sha256(text_value.encode()).hexdigest()
        if row["entry"] in ("f1_r1", "f1_rc"):
            assert source_hparams["f1"]["beta_anneal_steps"] == 3000
            assert actual_hparams["f1"]["beta_anneal_steps"] == 200000
        assert run["budget"] == 200000
        assert run["checkpoints"] == [10000, 50000, 200000]
        assert run["eval_contexts"] == "val" and run["eval_repair"] is True
