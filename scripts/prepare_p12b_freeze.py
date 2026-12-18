"""Prepare (do not execute) deterministic P12b config candidates from P12a records."""
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(10)
CHECKPOINTS = [10_000, 50_000, 200_000]
RC = {"lambda_init": 1.0, "eta": 0.01, "cadence": 100}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def build_configs(manifest, trigger):
    selected = manifest["selection"]
    entries = []
    for entry in ("f0_r1", "f1_r1", "f2_r3"):
        selection = selected[entry]
        run_id = selection["selected_config_id"]
        chosen = manifest["runs"][run_id]
        if chosen["slot"] != 1 or selection["selected_slot"] != 1:
            raise ValueError(f"{entry} no longer selects the recorded slot-1 default")
        config = chosen["config"]
        hparams = {"network": config["network"], entry.split("_")[0]: config[entry.split("_")[0]]}
        entries.append((entry, hparams, run_id, 1))
    if trigger.get("run_rc"):
        run_id = trigger.get("selected_f1_config_id")
        if not run_id:
            raise ValueError("R-C trigger is true but no selected F1 config is recorded")
        selected_f1 = manifest["runs"][run_id]
        if selected_f1["slot"] != trigger.get("selected_f1_slot"):
            raise ValueError("trigger selected F1 slot disagrees with manifest")
        # A5/A7: R-C inherits exactly the V-selected F1 configuration, never a
        # different F1 tuning run nominated by a mismatched trigger record.
        if run_id != selected["f1_r1"]["selected_config_id"]:
            raise ValueError("R-C trigger F1 run disagrees with the selected F1 run")
        f1cfg = selected_f1["config"]
        entries.append(("f1_rc", {"network": f1cfg["network"], "f1": f1cfg["f1"], "rc": RC},
                        run_id, selected_f1["slot"]))
    return entries


def prepare(root=ROOT):
    manifest_path = root / "results/p12a/manifest.json"
    trigger_path = root / "results/p12a/trigger.json"
    manifest_bytes, trigger_bytes = manifest_path.read_bytes(), trigger_path.read_bytes()
    manifest, trigger = json.loads(manifest_bytes), json.loads(trigger_bytes)
    candidates = build_configs(manifest, trigger)
    out = root / "configs/p12b"; out.mkdir(parents=True, exist_ok=True)
    table = root / "paper/tables/p12b_frozen_configs.csv"; table.parent.mkdir(parents=True, exist_ok=True)
    fields = ["entry", "seed", "source_run", "source_slot", "hyperparameters_json",
              "hyperparameters_sha256", "source_hyperparameters_json",
              "source_hyperparameters_sha256", "config_path", "config_sha256", "manifest_sha256",
              "trigger_sha256", "budget", "checkpoints", "eval_contexts",
              "eval_repair", "budget_includes_eval"]
    rows = []
    for entry, hparams, run_id, slot in candidates:
        # Preserve source (tuning) provenance separately from the exact P13
        # hyperparameters. F1 beta_anneal_steps changes from 3,000 to 200,000;
        # the old ledger incorrectly labelled tuning values as the run values.
        source_hp_json = json.dumps(hparams, sort_keys=True, separators=(",", ":"))
        deployed_hparams = json.loads(source_hp_json)
        if entry in ("f1_r1", "f1_rc"):
            deployed_hparams["f1"]["beta_anneal_steps"] = 200_000
        hp_json = json.dumps(deployed_hparams, sort_keys=True, separators=(",", ":"))
        hp_sha = sha256_bytes(hp_json.encode())
        for seed in SEEDS:
            config = {"entry": entry, "seed": seed, "budget": 200_000,
                      "checkpoints": CHECKPOINTS, "budget_includes_eval": False,
                      "eval_contexts": "val", "eval_repair": True,
                      "provisional": True, **deployed_hparams}
            config_json = json.dumps(config, sort_keys=True, indent=2) + "\n"
            config_sha = sha256_bytes(json.dumps(config, sort_keys=True,
                                                  separators=(",", ":")).encode())
            path = out / f"{entry}_seed{seed}.json"
            path.write_text(config_json)
            rows.append({"entry": entry, "seed": seed, "source_run": run_id,
                         "source_slot": slot, "hyperparameters_json": hp_json,
                         "hyperparameters_sha256": hp_sha,
                         "source_hyperparameters_json": source_hp_json,
                         "source_hyperparameters_sha256": sha256_bytes(source_hp_json.encode()),
                         "config_path": path.relative_to(root).as_posix(), "config_sha256": config_sha,
                         "manifest_sha256": sha256_bytes(manifest_bytes),
                         "trigger_sha256": sha256_bytes(trigger_bytes), "budget": 200_000,
                         "checkpoints": ";".join(map(str, CHECKPOINTS)),
                         "eval_contexts": "val", "eval_repair": True,
                         "budget_includes_eval": False})
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    return table


if __name__ == "__main__":
    print(prepare())
