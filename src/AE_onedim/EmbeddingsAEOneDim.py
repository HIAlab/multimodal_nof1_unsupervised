from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
import numpy as np
import torch.nn as nn
from src.AE_onedim.AE_onedim import AutoEncoderOneDim
from src.ImageDataset import create_trial_data_loaders, read_simulation_study, select_trials_with_legacy_labels
from src.AE_onedim.AE_utils import FINAL_IMAGE_SIZE, default_trans, non_trans
from src.config_utils import load_config

yaml_params = load_config()
SIMULATION_OR_PILOT = yaml_params["SIMULATION_OR_PILOT"]

RELEVANT_COLUMNS = yaml_params["RELEVANT_COLUMNS"]
if SIMULATION_OR_PILOT == "PILOT":
    TARGET_COLUMN = yaml_params["TARGET_COLUMN_AVGSCORE"]
else:
    TARGET_COLUMN = yaml_params["TARGET_COLUMN_SIMSEV"]

RELEVANT_COLUMNS = RELEVANT_COLUMNS + [TARGET_COLUMN]

class AnalyzeStudyAEOneDim:
    '''
    data_path:  Path in which to find the images and csv with metadata
    output_dir: Path where to store results
    split_number: if number of IDs has to be split into chunks, which split
    ids_to_keep: which IDs
    csv_file: metadata file of images

    '''
    def __init__(self, data_path, output_dir, split_number, ids_to_keep,treatment_column, target_column, csv_file="study.csv", *, direct_simulation=False):
        self.output_dir = output_dir
        self.data_path = data_path
        self.split_number = split_number
        self.study_df = (
            read_simulation_study(data_path, csv_file, ids_to_keep) if direct_simulation
            else self._read_study_params(csv_file, ids_to_keep)
        )
        self.treatment_column = treatment_column
        self.target_column = target_column

    def _read_study_params(self, study_file_path,ids_to_keep):

        study_file = Path(self.data_path) / study_file_path
        if SIMULATION_OR_PILOT != "PILOT" and not study_file.is_file():
            study_file = Path(self.data_path) / "images" / study_file_path
        sim_df = pd.read_csv(study_file)

        if SIMULATION_OR_PILOT == "PILOT":
            timestamp = "Timestamp (From Photo)(MMDD-YYYY-HHMMSS)"
            sim_df["_timestamp"] = pd.to_datetime(sim_df[timestamp], format="%m%d-%Y-%H%M%S")
            df_tsorted = sim_df.sort_values(["Id", "_timestamp"]).drop(columns="_timestamp")
            df_tsorted = df_tsorted.rename(columns = {c: c.replace("\n"," ").replace("\r","") for c in list(df_tsorted.columns)})



            score_columns = ['scores_siqiao', 'scores_siqi', 'scores_shuheng',
       'scores_xuliang', 'scores_joslyn']

            df_tsorted["AvgScore"] = df_tsorted[score_columns].mean(axis=1)
            df_tsorted["Path"] = f"{self.data_path}/" + df_tsorted["Id"].astype(str)

            sim_df = df_tsorted

            sim_df.rename(columns={"Image Id(Id-Timestamp)":"ImageFile",
                      "Intervention (Boolean)":"Intervention",
                      "Intervention\n(Boolean)":"Intervention"}, inplace=True)
            if "ImageId" not in sim_df.columns:
                timepoint = sim_df.groupby("Id").cumcount().astype(str)
                sim_df["ImageId"] = sim_df["Id"].astype(str) + "_" + timepoint
        elif not yaml_params.get("USE_METADATA_IMAGE_PATHS", False):
            image_root = Path(self.data_path) / "images"
            if not image_root.is_dir():
                image_root = Path(self.data_path)
            sim_df["Path"] = str(image_root)
            if not all((image_root / name).is_file() for name in sim_df["ImageFile"]):
                images = {}
                for image in image_root.rglob("*.png"):
                    if image.name in images:
                        raise ValueError(f"Duplicate simulation image name under {image_root}: {image.name}")
                    images[image.name] = str(image.parent)
                sim_df["Path"] = sim_df["ImageFile"].map(images)
                if sim_df["Path"].isna().any():
                    missing = sim_df.loc[sim_df["Path"].isna(), "ImageFile"].iloc[0]
                    raise FileNotFoundError(f"Missing simulation image under {image_root}: {missing}")


        if SIMULATION_OR_PILOT != "PILOT" and yaml_params.get("USE_LEGACY_SIMULATION_LABELS", False):
            return select_trials_with_legacy_labels(sim_df, ids_to_keep)

        df = sim_df.loc[sim_df["Id"].isin(ids_to_keep)]
        if df.empty:
            raise ValueError(f"No matching Id values in {self.data_path}/{study_file_path}")
        return df.reset_index(drop=True)

    def create_data_loader(self, batch_size, train_fraction=0.9):
        return create_trial_data_loaders(
            self.study_df, batch_size, default_trans, non_trans, train_fraction
        )

    def init_model(self, lr=0.0001):
        model = AutoEncoderOneDim()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_function = nn.MSELoss()
        hist=[]
        return model, optimizer, loss_function, hist


    def train_model(self, data_loader, model, n_epochs, optimizer, loss_function,
                    hist_loss=None, val_data_loader=None):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Training on {device}")
        model.to(device)

        hist_loss = [] if hist_loss is None else hist_loss
        start_epoch = max((entry["Epoch"] for entry in hist_loss), default=0)

        for epoch in range(start_epoch + 1, start_epoch + n_epochs + 1):
            print(f"Epoch number: {epoch}")
            model.train()
            for inputs, _ in data_loader:
                inputs = inputs.to(device)
                optimizer.zero_grad()
                _, decoded = model(inputs)
                loss = loss_function(decoded, inputs)
                loss.backward()
                optimizer.step()
                hist_loss.append({
                    "Epoch": epoch, "tp": datetime.now(), "loss": loss.item(), "train_valid": "train"
                })

            if val_data_loader is not None:
                model.eval()
                with torch.inference_mode():
                    for inputs, _ in val_data_loader:
                        inputs = inputs.to(device)
                        _, decoded = model(inputs)
                        hist_loss.append({
                            "Epoch": epoch, "tp": datetime.now(),
                            "loss": loss_function(decoded, inputs).item(), "train_valid": "valid",
                        })

        torch.save(model, f'{self.output_dir}/.temp_autoencoder_split_{self.split_number}.pth')
        pd.DataFrame(hist_loss).to_csv(f'{self.output_dir}/.temp_hist_split_{self.split_number}.csv')
        self.model=model
        self.hist_loss=hist_loss
        return model, hist_loss


    @torch.inference_mode()
    def create_embeddings(self, *, include_images=True):
        # Create empty results
        org_images = []
        res_images = []
        embeddings = []
        errors = []
        meta_data = []
        # Model to cpu (To have everything on the same device)
        # TODO: Allow GPU
        self.model.to("cpu").eval()


        # Iterate over all images in study_df
        for i, row in self.study_df.iterrows():
            # Load Image
            img = Image.open(f'{row["Path"]}/{row["ImageFile"]}'.replace("//","/")).convert("RGB").resize(FINAL_IMAGE_SIZE)
            img = non_trans(img)
            img = img.unsqueeze(0)

            # Predict
            _emb, _res = self.model(img)

            # Append results
            meta_data.append({c:row[c] for c in RELEVANT_COLUMNS})
            if include_images:
                org_images.append(img.numpy())
                res_images.append(_res.numpy())
            if _emb.shape != (1, 1):
                raise ValueError(f"Expected a single bottleneck value, got {_emb.shape}")
            embeddings.append(_emb.item())
            errors.append(nn.functional.mse_loss(_res, img).item())

        all_meta_data = pd.DataFrame(meta_data)
        all_meta_data["Embedding_1"] = embeddings
        all_meta_data["Reconstruction Error"] = errors
        output_file = Path(self.output_dir) / f"Embeddings_Meta_{self.split_number}.csv"
        pending_file = output_file.with_suffix(".tmp")
        all_meta_data.to_csv(pending_file, index=False)
        pending_file.replace(output_file)
        if include_images:
            return np.concatenate(org_images), np.concatenate(res_images), all_meta_data
        return None, None, all_meta_data
