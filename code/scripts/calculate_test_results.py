import argparse
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_utils import load_config, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate test results from embedding csv files.")
    parser.add_argument("--config", default=None, help="pilot, sim, or path to a config yaml")
    parser.add_argument("--dmmd", action="store_true", help="Include the DMMD test on raw embeddings")
    parser.add_argument("--onedim", action="store_true", help="Analyze the 1D embedding exports")
    parser.add_argument("--trial-results", action="store_true", help="Save individual trial results before aggregation")
    parser.add_argument("--embeddings-dir", type=Path, help="Exact input directory for a single scenario")
    parser.add_argument("--output-dir", type=Path, help="Exact directory for the results")
    parser.add_argument("--scenario", help="Select one simulation scenario")
    parser.add_argument("--radius", help="Select one radius")
    parser.add_argument("--tests", nargs="+", help="Override TESTS_TO_RUN from the configuration")
    parser.add_argument("--pca-target", choices=("PCA1_uni", "PCA1_uni_ind"), help="PC1 used by the 64D univariate tests")
    parser.add_argument("--pca-scores", type=Path, help="Save chunk and individual PC1 scores to this CSV")
    parser.add_argument("--log-file", type=Path, help="Write stdout to a new log file")
    args = parser.parse_args()
    if args.onedim and (args.pca_target or args.pca_scores):
        parser.error("The 1D job uses Embedding_1 directly and has no PCA options")
    if args.embeddings_dir is not None and (not args.scenario or not args.radius):
        parser.error("--embeddings-dir requires --scenario and --radius")
    return args


ARGS = parse_args()
CONFIG = load_config(ARGS.config)

STDOUT_PATH = ARGS.log_file or resolve_path(CONFIG["STDOUT_PATH"], CONFIG)
if ARGS.onedim and ARGS.log_file is None:
    STDOUT_PATH += ".onedim_tests"
Path(STDOUT_PATH).parent.mkdir(parents=True, exist_ok=True)
sys.stdout = open(STDOUT_PATH, "x" if ARGS.log_file else "w", buffering=1)

PREPATH = Path(resolve_path(CONFIG["EMBEDDINGS_PATH"], CONFIG))
if ARGS.onedim:
    PREPATH = PREPATH / "AE_onedim"
RESULTS_PATH = ARGS.output_dir or resolve_path(CONFIG["RESULTS_PATH"], CONFIG)
TREATMENT_COLUMN = CONFIG["TREATMENT_COLUMN"]
TESTS_TO_RUN = ARGS.tests or CONFIG["TESTS_TO_RUN"]
TARGET_COLUMN = "Embedding_1" if ARGS.onedim else (ARGS.pca_target or CONFIG["TARGET_COLUMN_PCA1"])
ALPHA = CONFIG["ALPHA"]
RADIUS = [ARGS.radius] if ARGS.radius else CONFIG["RADIUS"]
SCENARIOS = [ARGS.scenario] if ARGS.scenario else CONFIG["SCENARIOS"]
SIM = CONFIG["SIM"]
COLS_TO_GROUPBY = CONFIG["COLS_TO_GROUPBY"]


def main():
    print(f"SIM {SIM}")
    tests_to_run = list(TESTS_TO_RUN)
    if ARGS.dmmd and "dmmd" not in tests_to_run:
        tests_to_run.append("dmmd")
    if ARGS.onedim:
        from src.AE_onedim.complete_clean_test_utils_onedim import calculate_tests_from_onedim as calculate
        options = {"specific_dirs": CONFIG["SPECIFIC_DIRS"]}
    else:
        from src.clean_test_utils_consistent import calculate_tests_from_embeddings as calculate
        options = {"pca_scores_path": ARGS.pca_scores}
    results = calculate(
        prepath=PREPATH,
        radius=RADIUS,
        scenarios=SCENARIOS,
        treatment_column=TREATMENT_COLUMN,
        target_column=TARGET_COLUMN,
        tests_to_run=tests_to_run,
        cols_to_groupby=COLS_TO_GROUPBY,
        alpha_level=ALPHA,
        sim=SIM,
        return_trial_results=ARGS.trial_results,
        embeddings_dir=ARGS.embeddings_dir,
        **options,
    )
    results_dir = Path(RESULTS_PATH)
    results_dir.mkdir(parents=True, exist_ok=True)
    mode = "pilot" if not SIM else "sim"
    prefix = "onedim" if ARGS.onedim else "geordnet"
    pd.to_pickle(results, results_dir / f"{prefix}_calculated_test_results_{mode}.pkl")


if __name__ == "__main__":
    main()
