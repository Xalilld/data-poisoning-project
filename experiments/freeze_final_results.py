"""Fige un instantané vérifié ou contrôle ses empreintes, sans réentraîner."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from final_experiments import ROOT


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_analysis(result_dir):
    detection = pd.read_csv(result_dir / "detection_all_seeds.csv")
    subgroups = pd.read_csv(result_dir / "error_subgroups.csv")
    keys = ["seed", "attack", "poison_rate", "detector"]
    expected = detection.set_index(keys)[["tp", "tn", "fp", "fn"]].sort_index()
    assert subgroups.groupby(keys).feature.nunique().eq(8).all()
    for _, group in subgroups.groupby("feature"):
        actual = group.groupby(keys)[["tp", "tn", "fp", "fn"]].sum().sort_index()
        pd.testing.assert_frame_equal(actual, expected)
    pooled = pd.read_csv(result_dir / "error_subgroups_pooled.csv")
    by = ["attack", "poison_rate", "detector", "feature", "feature_value"]
    actual = subgroups.groupby(by)[["tp", "tn", "fp", "fn", "n", "n_clean", "n_poisoned"]].sum().sort_index()
    stored = pooled.set_index(by)[actual.columns].sort_index()
    pd.testing.assert_frame_equal(actual, stored)
    for frame in [pooled, subgroups]:
        np.testing.assert_allclose(frame.false_positive_rate, frame.fp / frame.n_clean.replace(0, np.nan), equal_nan=True)
        np.testing.assert_allclose(frame.false_negative_rate, frame.fn / frame.n_poisoned.replace(0, np.nan), equal_nan=True)
    examples = pd.read_csv(result_dir / "error_examples.csv")
    assert examples.groupby(keys + ["error_type"]).size().le(5).all()
    assert examples.error_type.isin(["FP", "FN"]).all()
    assert not examples.duplicated(keys + ["sample_id"]).any()
    assert examples.loc[examples.error_type.eq("FP"), "is_removed"].all()
    assert not examples.loc[examples.error_type.eq("FP"), "is_poisoned"].any()
    assert not examples.loc[examples.error_type.eq("FN"), "is_removed"].any()
    assert examples.loc[examples.error_type.eq("FN"), "is_poisoned"].all()
    hist = pd.read_csv(result_dir / "score_histograms.csv")
    histogram_totals = hist.groupby(keys).n.sum().sort_index()
    continuous = detection.loc[detection.score_kind.ne("binary_only")].set_index(keys)
    np.testing.assert_array_equal(histogram_totals.index, continuous.sort_index().index)
    np.testing.assert_array_equal(histogram_totals, continuous.sort_index().n_train_poisoned)


def freeze(result_dir):
    frozen_path = result_dir / "FROZEN.json"
    if frozen_path.exists():
        raise FileExistsError("Instantané déjà figé ; utiliser --verify ou un nouveau dossier.")
    validation = json.loads((result_dir / "validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS"
    tests = (result_dir / "test_validation.log").read_text(encoding="utf-8-sig")
    assert "Ran 8 tests" in tests and "\nOK" in tests
    review = json.loads((result_dir / "figure_review.json").read_text(encoding="utf-8"))
    assert review["status"] == "PASS" and review["figures_reviewed"] == 9
    assert len(list((result_dir / "figures").glob("*.png"))) == 9
    assert len(list((result_dir / "figures").glob("*.pdf"))) == 9
    manifest = json.loads((result_dir / "run_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["source_sha256"].items():
        assert sha256(ROOT / relative) == expected, f"Code modifié depuis le calcul : {relative}"
    validate_analysis(result_dir)
    files = sorted(p for p in result_dir.rglob("*") if p.is_file())
    code_files = sorted((ROOT / "experiments").glob("*final*.py"))
    outside = [ROOT / "README.md", ROOT / "notes/semaine8.md", *code_files]
    # Les empreintes des sources du calcul restent vérifiables sans recopier src/ dans le livrable.
    references = {relative: value for relative, value in manifest["source_sha256"].items()}
    references.update({str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in outside})
    record = {
        "status": "FROZEN", "hash_algorithm": "SHA-256",
        "meaning": "immutable snapshot by checksum; no claim of OS read-only permissions",
        "result_files": {str(p.relative_to(result_dir)).replace("\\", "/"): sha256(p) for p in files},
        "project_files": references,
        "data_sha256": manifest["data_sha256"],
        "validation": "240 evaluations, 84 detection summaries, 8 unit tests; full audit and error-analysis checks passed",
    }
    frozen_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Résultats figés : {len(files)} fichiers de résultats et {len(references)} fichiers de projet.")


def verify(result_dir):
    record = json.loads((result_dir / "FROZEN.json").read_text(encoding="utf-8"))
    assert record["status"] == "FROZEN"
    for relative, expected in record["result_files"].items():
        assert sha256(result_dir / relative) == expected, f"Résultat modifié : {relative}"
    for relative, expected in record["project_files"].items():
        assert sha256(ROOT / relative) == expected, f"Fichier de projet modifié : {relative}"
    print("Instantané final : toutes les empreintes correspondent.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/final/week8")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else freeze)(args.result_dir)


if __name__ == "__main__":
    main()
