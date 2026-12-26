"""The run summary: mean over seeds, and the head / medium / tail columns of the long tail."""

import os
import subprocess
from pathlib import Path

import numpy as np

from moeddi.analysis.summarize_runs import collect, group_note, table

ROOT = Path(__file__).resolve().parents[1]


def _dump(folder, predictions, labels, train_counts=None):
    folder.mkdir(parents=True)
    probabilities = np.eye(4, dtype=np.float16)[predictions]
    extra = {} if train_counts is None else {"train_counts": np.asarray(train_counts)}
    np.savez_compressed(folder / "test_predictions.npz", probabilities=probabilities,
                        labels=labels.astype(np.int16), label_values=np.arange(4), **extra)


def test_summary_has_head_medium_tail_columns_by_training_rows(tmp_path):
    labels = np.array([0] * 6 + [1] * 3 + [2] * 2 + [3])
    counts = [900, 60, 12, 5]  # head, medium, tail, tail
    right = labels.copy()
    tail_missed = np.where(labels >= 2, 0, labels)  # every tail row called class 0
    _dump(tmp_path / "tddi_X_s1", tail_missed, labels, counts)
    _dump(tmp_path / "tddi_X_s2", tail_missed, labels, counts)
    _dump(tmp_path / "moeddi_X_s1", right, labels, counts)
    _dump(tmp_path / "other_Y_s1", right, labels, counts)  # another tag: not collected
    found = collect(tmp_path, "X", low_support=50)
    assert sorted(found) == ["moeddi", "tddi"] and len(found["tddi"]) == 2
    assert found["moeddi"][0][1]["macro_f1_tail"] == 1.0
    assert found["tddi"][0][1]["macro_f1_tail"] == 0.0
    assert found["tddi"][0][1]["macro_f1_medium"] == 1.0
    text = table(found)
    assert "macro_f1_head | macro_f1_medium | macro_f1_tail" in text
    assert "| tddi | 1,2 |" in text and "1.0000 (1 seed)" in text
    note = group_note(found, 20, 100)
    assert "tail: 2 classes with 3 test rows" in note and "head: 1 classes with 6 test rows" in note


def test_older_dumps_without_training_counts_still_give_a_table(tmp_path):
    labels = np.array([0, 0, 1, 2, 3])
    _dump(tmp_path / "tddi_X_s1", labels, labels)
    found = collect(tmp_path, "X", low_support=50)
    assert "n/a" in table(found) and "No head / medium / tail columns" in group_note(found, 20, 100)


def _matrix(group, **env):
    run = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_matrix.sh"), group], cwd=ROOT, text=True,
        capture_output=True, check=True,
        env={**os.environ, "DRY_RUN": "1", "CLEAN": "DDI2025", "STD": "/nowhere", **env},
    )
    return [line for line in run.stdout.splitlines() if "moeddi.training.train" in line]


def test_every_run_of_the_matrix_is_selected_by_the_same_metric():
    commands = _matrix("all", SEEDS="2026")
    # 9 package1 + 6 scaling + 7 looped + 2 variants
    assert len(commands) == 24 and all("--selection-metric macro_f1" in c for c in commands)
    cold = ("moeddi_legacy", "moeddi_light", "looped_k4_DDI2025")
    assert not any("--tddi-pretrain" in c for c in commands if any(name in c for name in cold))
    assert all("--tddi-pretrain" in c for c in commands if "_residual_DDI2025" in c)
    package = _matrix("package1")
    assert len(package) == 27  # 9 configs x 3 seeds
    backbone = [c for c in package if "backbone_only" in c]
    assert len(backbone) == 3 and all("--tddi-pretrain" in c for c in backbone)
    # each warm start names the T-DDI of its own seed
    assert all(f"tddi_DDI2025_s{seed}/" in c for c in backbone for seed in [c.split("_s")[-1][:4]])
    main = _matrix("main")
    assert len(main) == 24 and main == _matrix("")  # 8 configs x 3 seeds, the default group
    assert [c.split("--run-name ")[1].split("_DDI2025")[0] for c in main if "_s2026" in c] == [
        "tddi", "backbone_only", "moeddi", "residual_mlp", "moeddi_uniform_router",
        "moeddi_random_family", "looped_k1_residual", "looped_k4_residual"]
    smoke = _matrix("main", SEEDS="2026", SMOKE="1", EPOCHS="40")
    assert all("--epochs 6 --max-steps-per-epoch 2" in c and "_DDI2025_smoke_s2026" in c
               for c in smoke) and not any("_e40" in c for c in smoke)
    other = _matrix("baselines", SEEDS="2026", SELECT="accuracy")
    assert all("--selection-metric accuracy" in c and "_sel-accuracy_s2026" in c for c in other)


def test_explain_script_names_the_run_of_the_matrix_and_refuses_what_it_cannot_do(tmp_path):
    def explain(**env):
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_explain.sh")], cwd=ROOT, text=True,
            capture_output=True,
            env={**os.environ, "STD": "/nowhere", "MOEDDI_RUNS_DIR": str(tmp_path), **env},
        )

    other = explain(CLEAN="DeepDDI_86")
    assert other.returncode == 1 and "need CLEAN=DDI2025" in other.stdout
    for env, folder in (({"EPOCHS": "40"}, "moeddi_DDI2025_e40_s2026"),
                        ({"SMOKE": "1", "EPOCHS": "40"}, "moeddi_DDI2025_smoke_s2026"),
                        ({"EPOCHS": "40", "VARIANT": "unseen_drug_one_s2026", "SEED": "2027",
                          "MODEL": "backbone_only"},
                         "backbone_only_DDI2025_unseen_drug_one_s2026_e40_s2027")):
        missing = explain(**env)
        assert missing.returncode == 1 and f"{folder}/best_DDI2025.pt" in missing.stdout
