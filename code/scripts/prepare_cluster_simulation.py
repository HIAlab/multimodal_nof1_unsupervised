"""Check an existing simulation or convert ABAB trajectories to a study.csv."""

import argparse
from pathlib import Path
import re

import pandas as pd

from cluster_simulation_tests import N_OBSERVATIONS, N_TRIALS, SCENARIOS


def from_trajectories(source, radius, scenario):
    columns = ["trial_id", "timepoint", "intervention", "scenario", "image_path", "circle_count", "radius_px"]
    data = pd.read_csv(source / "trajectories.csv", usecols=columns, dtype={"trial_id": str})
    if not data["radius_px"].eq(float(radius[3:].replace("_", "."))).all():
        raise ValueError(f"Radius in {source / 'trajectories.csv'} does not match {radius}")
    source_ids = sorted(data["trial_id"].unique())
    tag = {"no_effect": "H0", "strong_effect": "H1"}[scenario]
    data = data.loc[data["scenario"].eq(tag)].copy()
    data["Id"] = data["trial_id"].map({ident: index for index, ident in enumerate(source_ids)})
    data["ImageId"] = data["Id"].astype(str) + "_" + data["timepoint"].astype(str)
    paths = [source / name for name in data["image_path"]]
    data["Path"] = [str(path.parent) for path in paths]
    data["ImageFile"] = [path.name for path in paths]
    return data.rename(columns={"trial_id": "SourceTrialId", "intervention": "Intervention",
                                "circle_count": "Simulated_severity"}).drop(
        columns=["image_path", "radius_px", "scenario"]
    )


def validate_metadata(data, scenario):
    columns = ["Id", "ImageId", "ImageFile", "Path", "Intervention", "Simulated_severity"]
    if data[columns].isna().any().any() or not data["Intervention"].isin((0, 1)).all():
        raise ValueError(f"Missing metadata or invalid intervention values in {scenario}")
    trials = data.groupby("Id")
    if (set(trials.groups) != set(range(N_TRIALS)) or not trials.size().eq(N_OBSERVATIONS).all()
            or not trials["ImageId"].nunique().eq(N_OBSERVATIONS).all()
            or not trials["Intervention"].nunique().eq(2).all()):
        raise ValueError(f"{scenario} must contain IDs 0–{N_TRIALS - 1} with {N_OBSERVATIONS} distinct observations and both conditions per trial")


def validate(data, scenario):
    validate_metadata(data, scenario)
    paths = {Path(folder) / name for folder, name in zip(data["Path"], data["ImageFile"])}
    missing = next((path for path in paths if not path.is_file()), None)
    if missing is not None:
        raise FileNotFoundError(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("data_root", type=Path, help="Trajectory directory or existing scenario directory")
    parser.add_argument("output_dir", type=Path, nargs="?", help="Destination for the new study.csv")
    parser.add_argument("--check-existing", action="store_true", help="Check trial counts and image paths without writing files")
    parser.add_argument("--radius", default="rad10")
    args = parser.parse_args()
    if args.check_existing:
        if args.output_dir is not None:
            parser.error("--check-existing takes a scenario directory and no output directory")
        study_dir = args.data_root.resolve(strict=True)
        from src.config_utils import load_config

        config = load_config("sim")
        from src.ImageDataset import read_simulation_study

        data = read_simulation_study(study_dir, config["CSV_FILE_SIMULATION"], range(N_TRIALS))
        validate_metadata(data, args.scenario)
        print(f"{study_dir}: {N_TRIALS} trials, {len(data)} observations with image files")
        return
    if args.output_dir is None:
        parser.error("output_dir is required when converting trajectories")

    radius = args.radius
    if re.fullmatch(r"rad\d+(?:[._]\d+)?", radius) is None:
        parser.error("--radius must be a label such as rad10")
    source = args.data_root.resolve(strict=True)
    if not (source / "trajectories.csv").is_file():
        source = source / f"radius_{radius[3:].replace('.', '_')}"
    data = from_trajectories(source, radius, args.scenario)
    validate(data, args.scenario)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "study.csv"
    data.to_csv(destination, index=False, mode="x")
    print(destination.resolve())


if __name__ == "__main__":
    main()
