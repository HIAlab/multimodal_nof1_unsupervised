from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import ToTensor, Resize, Compose
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from src.config_utils import load_config

yaml_params = load_config()

RELEVANT_COLUMNS = yaml_params["RELEVANT_COLUMNS"]
SIMULATION_OR_PILOT = yaml_params["SIMULATION_OR_PILOT"]
if SIMULATION_OR_PILOT == "PILOT":
    TARGET_COLUMN = yaml_params["TARGET_COLUMN_AVGSCORE"]
else:
    TARGET_COLUMN = yaml_params["TARGET_COLUMN_SIMSEV"]

RELEVANT_COLUMNS = RELEVANT_COLUMNS + [TARGET_COLUMN]


def read_simulation_study(study_dir, csv_file, ids_to_keep):
    """Read an existing study manifest and locate images for the requested trials."""
    study_dir = Path(study_dir)
    image_root = study_dir / "images"
    metadata = study_dir / csv_file
    if not metadata.is_file():
        metadata = image_root / csv_file
    legacy_layout = study_dir.parent.name.endswith("_no_drift_white_spots_images_resized")
    if legacy_layout and not metadata.is_file():
        raise FileNotFoundError(
            f"Missing {csv_file} in {study_dir} or {image_root}; "
            "use the scenario manifest from the original simulation."
        )
    data = pd.read_csv(metadata).rename(columns={"Intervention (Boolean)": "Intervention"})
    data = data.loc[data["Id"].isin(ids_to_keep)].copy()

    if legacy_layout:
        image_root = study_dir / "1"
        if not image_root.is_dir():
            raise FileNotFoundError(f"Missing simulation image directory: {image_root}")
        for name in data["ImageFile"].unique():
            if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Expected an image filename in {metadata}, got {name!r}")
            path = image_root / name
            if not path.is_file():
                raise FileNotFoundError(f"Image listed in {metadata} is missing: {path}")
        data["Path"] = str(image_root)
        return select_trials_with_legacy_labels(data, ids_to_keep)

    if not image_root.is_dir():
        image_root = study_dir

    indexed = None
    locations = []
    for row in data.to_dict("records"):
        name = row["ImageFile"]
        recorded = row.get("Path")
        location = study_dir / str(recorded) / name
        if pd.notna(recorded) and location.is_file():
            path = location
        elif (image_root / name).is_file():
            path = image_root / name
        else:
            if indexed is None:
                indexed = {}
                for image in image_root.rglob("*"):
                    if image.is_file():
                        indexed.setdefault(image.name, []).append(image)
            matches = indexed.get(name, [])
            if len(matches) != 1:
                raise ValueError(f"Expected one file named {name} under {image_root}; found {len(matches)}")
            path = matches[0]
        locations.append(path)
    data["Path"] = [str(path.parent) for path in locations]
    data["ImageFile"] = [path.name for path in locations]
    return select_trials_with_legacy_labels(data, ids_to_keep)


def select_trials_with_legacy_labels(data, ids_to_keep):
    """Use the first condition of each trial as the True group in the legacy exports."""
    trials = data.loc[data["Id"].isin(ids_to_keep)].copy()
    if trials.empty:
        raise ValueError("No matching trial Ids in the study metadata.")
    trials["phase"] = trials["Intervention"]
    first_condition = trials.groupby("Id", sort=False)["Intervention"].transform(lambda labels: labels.iloc[0])
    trials["Intervention"] = trials["Intervention"].eq(first_condition)
    return trials.sort_values(["Id", "ImageId"]).reset_index(drop=True)


def create_trial_data_loaders(df, batch_size, train_transform, test_transform, train_fraction):
    """Split by Id before loading images, keeping each trial on one side."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between 0 and 1.")

    image_trial_ids = df["Id"]
    if image_trial_ids.isna().any():
        raise ValueError("Every image must have a trial Id for a train/test split.")

    trial_ids = sorted(image_trial_ids.unique(), key=str)
    if len(trial_ids) < 2:
        raise ValueError("At least two distinct trial Ids are required for a train/test split.")

    shuffled_ids = np.random.default_rng(100).permutation(trial_ids)
    n_train = max(1, int(train_fraction * len(trial_ids)))
    train_mask = image_trial_ids.isin(shuffled_ids[:n_train])
    train_dataset = ImageDataset(df.loc[train_mask], train_transform)
    test_dataset = ImageDataset(df.loc[~train_mask], test_transform)
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
    )


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, df, transform):
        self.xs = []
        self.res_data = []
        self.transform = transform

        prep_trans = Compose([
          Resize((300, 300)),
        ])

        for i, row in df.iterrows():
            im = Image.open(f'{row["Path"]}/{row["ImageFile"]}').convert("RGB")

            self.xs.append(prep_trans(im))

            self.res_data.append({c:row[c] for c in RELEVANT_COLUMNS})
    

    def __getitem__(self, i):
        return self.transform(self.xs[i]), self.res_data[i]

    def __len__(self):
        return len(self.xs)
