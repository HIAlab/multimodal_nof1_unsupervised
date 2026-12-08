import argparse
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_utils import load_config, parse_range_like, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Create AE embeddings for pilot or simulation.")
    parser.add_argument("--config", default=None, help="pilot, sim, or path to a config yaml")
    parser.add_argument("--study-dir", type=Path, help="Directory for a single simulation scenario with study.csv")
    parser.add_argument("--output-dir", type=Path, help="Destination for this embedding export")
    parser.add_argument("--chunk", type=int, help="Run just this zero-based chunk")
    parser.add_argument("--resume", action="store_true", help="Skip completed embedding CSVs")
    args = parser.parse_args()
    if args.study_dir is not None and args.output_dir is None:
        parser.error("--study-dir requires --output-dir")
    return args


ARGS = parse_args()
CONFIG = load_config(ARGS.config)
if ARGS.study_dir is not None and not CONFIG["SIM"]:
    raise SystemExit("--study-dir requires a simulation configuration.")

STDOUT_PATH = resolve_path(CONFIG["STDOUT_PATH"], CONFIG) + ".onedim_train"
if ARGS.study_dir is not None:
    log_name = f"train_{ARGS.chunk}.log" if ARGS.chunk is not None else "train.log"
    STDOUT_PATH = str(ARGS.output_dir / "logs" / log_name)
Path(STDOUT_PATH).parent.mkdir(parents=True, exist_ok=True)
sys.stdout = open(STDOUT_PATH, "w", buffering=1)

DATA_DIR_PATH = resolve_path(CONFIG["DATA_DIR_PATH"], CONFIG)
OUTPUT_DIR_PATH = Path(resolve_path(CONFIG["OUTPUT_DIR_PATH"], CONFIG)) / "AE_onedim"
SPECIFIC_DIRS = CONFIG["SPECIFIC_DIRS"]
N_EPOCHS = CONFIG["N_EPOCHS"]
BATCH_SIZE = CONFIG["BATCH_SIZE"]
LEARNING_RATE = CONFIG["LEARNING_RATE"]
MAX_CHUNK_SIZE = CONFIG["MAX_CHUNK_SIZE"]
FIRST_CHUNK = CONFIG["FIRST_CHUNK"]
LAST_CHUNK = CONFIG["LAST_CHUNK"]
RECREATE = CONFIG["RECREATE"] and not ARGS.resume
TREATMENT_COLUMN = CONFIG["TREATMENT_COLUMN"]
SIM = CONFIG["SIM"]

ALL_IDS = parse_range_like(CONFIG["ALL_IDS"])
if isinstance(ALL_IDS, range):
    ALL_IDS = list(ALL_IDS)
if ARGS.chunk is not None:
    if ARGS.chunk < 0 or ARGS.chunk * MAX_CHUNK_SIZE >= len(ALL_IDS):
        raise SystemExit(f"Chunk {ARGS.chunk} is outside the configured ALL_IDS and MAX_CHUNK_SIZE.")
    FIRST_CHUNK, LAST_CHUNK = ARGS.chunk, ARGS.chunk + 1

CSV_FILE = CONFIG["CSV_FILE_SIMULATION" if SIM else "CSV_FILE_PILOT"]

from src.AE_onedim.EmbeddingsAEOneDim import AnalyzeStudyAEOneDim


def collect_dataset_paths(data_dir_path, output_dir_path, specific_dirs):
    data_dir = Path(data_dir_path)
    output_dir = Path(output_dir_path)
    specific_dirs = {Path(directory) for directory in specific_dirs}
    if not SIM:
        for directory in sorted(specific_dirs or {Path(".")}):
            yield data_dir / directory, output_dir / directory
        return

    for radius in CONFIG["RADIUS"]:
        for scenario in CONFIG["SCENARIOS"]:
            legacy = Path(f"{radius}_no_drift_white_spots_images_resized", scenario)
            documented = Path(f"{radius}_simulated_images", scenario)
            relative = Path(radius, scenario)
            candidates = (relative, legacy, documented)
            if specific_dirs and not any(
                candidate in specific_dirs or candidate.parent in specific_dirs
                for candidate in candidates
            ):
                continue
            for candidate in candidates:
                source = data_dir / candidate
                if (source / CSV_FILE).is_file() or (source / "images" / CSV_FILE).is_file():
                    yield source, output_dir / relative
                    break
            else:
                raise FileNotFoundError(f"No {CSV_FILE} for {radius}/{scenario} under {data_dir}")


def main(data_dir_path: str, output_dir_path: Path, all_ids: list, max_chunk_size: int, first_chunk: int, last_chunk: int, specific_dirs: list, *, direct_simulation=False):
    datasets = ([(Path(data_dir_path), Path(output_dir_path))] if direct_simulation
                else list(collect_dataset_paths(data_dir_path, output_dir_path, specific_dirs)))
    if not datasets:
        raise ValueError("No datasets match SPECIFIC_DIRS, RADIUS and SCENARIOS.")
    for data_path, output_dir in datasets:
        print(f"#### Start Analysing {data_path}")

        split_ids = np.split(all_ids, np.arange(max_chunk_size, len(all_ids), max_chunk_size))
        split_numbers = list(range(len(split_ids)))

        if first_chunk != last_chunk:
            split_ids = split_ids[first_chunk:last_chunk]
            split_numbers = split_numbers[first_chunk:last_chunk]

        for split_idx, ids_to_keep in enumerate(split_ids):
            split_number = split_numbers[split_idx]
            output_dir.mkdir(parents=True, exist_ok=True)
            target_file = output_dir / f"Embeddings_Meta_{split_number}.csv"
            if RECREATE or not target_file.exists():
                print("Computing embedding file.")
                analysis = AnalyzeStudyAEOneDim(
                    data_path,
                    str(output_dir),
                    split_number,
                    ids_to_keep,
                    TREATMENT_COLUMN,
                    "Embedding_1",
                    csv_file=CSV_FILE,
                    **({"direct_simulation": True} if direct_simulation else {}),
                )
                data_loader, val_data_loader = analysis.create_data_loader(batch_size=BATCH_SIZE)
                model, optimizer, loss_function, hist = analysis.init_model(lr=LEARNING_RATE)
                model, hist_loss = analysis.train_model(
                    data_loader=data_loader,
                    model=model,
                    n_epochs=N_EPOCHS,
                    optimizer=optimizer,
                    loss_function=loss_function,
                    hist_loss=hist,
                    val_data_loader=val_data_loader,
                )
                del data_loader, val_data_loader
                analysis.create_embeddings(include_images=False)
                del analysis, model, optimizer, hist_loss
            else:
                print("Embedding file already exists. Skipping.")


if __name__ == "__main__":
    main(
        data_dir_path=str(ARGS.study_dir.resolve()) if ARGS.study_dir else DATA_DIR_PATH,
        output_dir_path=ARGS.output_dir.resolve() if ARGS.output_dir else OUTPUT_DIR_PATH,
        all_ids=ALL_IDS,
        max_chunk_size=MAX_CHUNK_SIZE,
        first_chunk=FIRST_CHUNK,
        last_chunk=LAST_CHUNK,
        specific_dirs=SPECIFIC_DIRS,
        direct_simulation=ARGS.study_dir is not None,
    )
