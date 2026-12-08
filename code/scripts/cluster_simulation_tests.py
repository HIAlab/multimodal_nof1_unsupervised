"""Evaluate the four simulation tests on complete, previously exported trials."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config_utils import load_config


SCENARIOS = ("no_effect", "strong_effect")
N_TRIALS = 1000
N_OBSERVATIONS = 56
ALPHA = 0.05
TEST_COLUMNS = {
    "t-test": "ttest_results",
    "lmar1": "lm_ar1_results_intervention",
    "scipy": "scipy_AB",
    "dmmd": "dmmd_results",
}


def read_trial_index(folder, dimension):
    files = sorted(folder.glob("Embeddings_Meta_*.csv"))
    if not files:
        raise FileNotFoundError(f"No Embeddings_Meta_*.csv files under {folder}")
    expected = {f"Embedding_{i}" for i in range(1, dimension + 1)}
    trial_ids = set()
    constant_trials = 0
    for file in files:
        data = pd.read_csv(file).rename(columns={"Intervention (Boolean)": "Intervention"})
        columns = [column for column in data if column.startswith("Embedding_")]
        if set(columns) != expected or not np.isfinite(data[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"Expected {dimension} finite embedding features in {file}")
        if data[["Id", "ImageId", "Intervention"]].isna().any().any() or not data["Intervention"].isin((0, 1)).all():
            raise ValueError(f"Missing IDs or invalid intervention labels in {file}")
        for ident, rows in data.groupby("Id", sort=False):
            ident = str(ident)
            if ident in trial_ids or len(rows) != N_OBSERVATIONS or rows["ImageId"].nunique() != N_OBSERVATIONS:
                raise ValueError(f"Expected exactly {N_OBSERVATIONS} distinct images in one file for trial {ident}: {file}")
            if rows["Intervention"].nunique() != 2:
                raise ValueError(f"Both intervention groups must be present in trial {ident}: {file}")
            trial_ids.add(ident)
            constant_trials += rows[columns].nunique().eq(1).all()
    if len(trial_ids) != N_TRIALS:
        raise ValueError(f"Expected {N_TRIALS} trials under {folder}; found {len(trial_ids)}")
    return sorted(trial_ids), int(constant_trials)


def summarize(trial_results, trials_by_scenario, dimension, radius, constant_trials, alpha, target_column):
    records = []
    pvalues = []
    for scenario, ids in trials_by_scenario.items():
        rows = trial_results.loc[trial_results["scenario"].eq(scenario)]
        rows = rows.loc[rows["test"].isin(TEST_COLUMNS.values())]
        wide = rows.pivot(index="ID", columns="test", values="value")
        if not wide.index.isin(ids).all():
            raise ValueError(f"Unexpected trial ID in the {dimension}D results for {scenario}")
        wide = wide.reindex(index=list(ids), columns=list(TEST_COLUMNS.values()))
        for test, column in TEST_COLUMNS.items():
            values = pd.to_numeric(wide[column], errors="coerce")
            valid = np.isfinite(values) & values.between(0, 1)
            values = values.where(valid)
            n_valid = int(valid.sum())
            n_below_alpha = int(values.lt(alpha).sum())
            test_target = "raw_embeddings" if test == "dmmd" and dimension == 64 else target_column
            records.append({
                "dimension": dimension, "radius": radius, "scenario": scenario, "test": test,
                "target_column": test_target,
                "alpha": alpha, "n_trials": len(ids), "n_valid_p": n_valid,
                "n_missing_p": len(ids) - n_valid, "n_p_lt_alpha": n_below_alpha,
                "proportion_p_lt_alpha": n_below_alpha / len(ids),
                "n_constant_trials": constant_trials[scenario],
            })
            pvalues.append(pd.DataFrame({
                "dimension": dimension, "radius": radius, "scenario": scenario, "test": test,
                "target_column": test_target,
                "Id": values.index, "p_value": values.to_numpy(),
            }))
    return pd.DataFrame(records), pd.concat(pvalues, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimension", type=int, choices=(1, 64), help="Autoencoder bottleneck dimension")
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("embeddings_dir", type=Path, help="Directory with this scenario's Embeddings_Meta_*.csv")
    parser.add_argument("output_dir", type=Path, help="Exact destination for this analysis")
    parser.add_argument("--config", default="sim", help="Base YAML for the analysis")
    parser.add_argument("--radius", default="rad10", help="Radius directory label, such as rad10")
    parser.add_argument("--pca-target", choices=("PCA1_uni", "PCA1_uni_ind"), help="PC1 for the 64D univariate tests")
    args = parser.parse_args()
    dimension = args.dimension
    if dimension == 1 and args.pca_target:
        parser.error("--pca-target is only available for 64D")
    config = load_config(args.config)
    if not config["SIM"]:
        parser.error("A simulation configuration is required")
    target_column = "Embedding_1" if dimension == 1 else (args.pca_target or config["TARGET_COLUMN_PCA1"])

    ids, n_constant = read_trial_index(args.embeddings_dir, dimension)
    print(f"{dimension}D {args.scenario}: {len(ids)} verified trials; constant embeddings in {n_constant} trials")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_file = output / "test_summary.csv"
    pvalues_file = output / f"pvalues_{dimension}d.csv"
    log_file = output / "tests.log"
    pca_file = output / "pca_scores_64d.csv"
    prefix = "onedim" if dimension == 1 else "geordnet"
    raw_results = output / f"{prefix}_calculated_test_results_sim.pkl"
    for file in (summary_file, pvalues_file, log_file, pca_file, raw_results):
        if file.exists():
            raise FileExistsError(f"Analysis output already exists: {file}")

    flags = ["--onedim"] if dimension == 1 else ["--pca-scores", str(pca_file)]
    if args.pca_target:
        flags.extend(["--pca-target", args.pca_target])
    print(f"Results directory: {output}")
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("calculate_test_results.py")),
         "--config", config["_CONFIG_PATH"], "--radius", args.radius, "--scenario", args.scenario,
         "--embeddings-dir", str(args.embeddings_dir.resolve()), "--output-dir", str(output),
         "--log-file", str(log_file), "--trial-results", *flags, "--tests", *TEST_COLUMNS], check=True,
    )
    results = pd.read_pickle(raw_results)
    report, pvalues = summarize(results, {args.scenario: ids}, dimension, args.radius,
                                {args.scenario: n_constant}, config.get("ALPHA", ALPHA), target_column)
    pvalues.to_csv(pvalues_file, index=False, mode="x")
    report.to_csv(summary_file, index=False, mode="x")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
