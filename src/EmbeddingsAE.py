from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch.nn as nn
from src.AE import AutoEncoder
from src.ImageDataset import create_trial_data_loaders, read_simulation_study, select_trials_with_legacy_labels
from src.AE_utils import default_trans, non_trans
from src.config_utils import load_config

yaml_params = load_config()
FINAL_IMAGE_SIZE = yaml_params["FINAL_IMAGE_SIZE"]
SIMULATION_OR_PILOT = yaml_params["SIMULATION_OR_PILOT"]
if isinstance(FINAL_IMAGE_SIZE, str):
    FINAL_IMAGE_SIZE = eval(FINAL_IMAGE_SIZE)

RELEVANT_COLUMNS = yaml_params["RELEVANT_COLUMNS"]
if SIMULATION_OR_PILOT == "PILOT":
    TARGET_COLUMN = yaml_params["TARGET_COLUMN_AVGSCORE"]
else:
    TARGET_COLUMN = yaml_params["TARGET_COLUMN_SIMSEV"]

RELEVANT_COLUMNS = RELEVANT_COLUMNS + [TARGET_COLUMN]

class AnalyzeStudyAE():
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
        
        sim_df = pd.read_csv(f"{self.data_path}/{study_file_path}")
        sim_ids = sim_df["Id"].unique()

        if SIMULATION_OR_PILOT == "PILOT":
            sorted_ids = []
            for i in sim_ids:
                s = sim_df[sim_df['Id'] == i].sort_values('Timestamp (From Photo)(MMDD-YYYY-HHMMSS)')
                sorted_ids.append(s)
            df_tsorted = pd.concat(sorted_ids, ignore_index=True)
            df_tsorted = df_tsorted.rename(columns = {c: c.replace("\n"," ").replace("\r","") for c in list(df_tsorted.columns)})

            

            score_columns = ['scores_siqiao', 'scores_siqi', 'scores_shuheng',
       'scores_xuliang', 'scores_joslyn']
            
            df_tsorted["AvgScore"] = df_tsorted[score_columns].mean(axis=1)
            df_tsorted["Path"] = f"{self.data_path}/" + df_tsorted["Id"].astype(str)

            sim_df = df_tsorted
           
            sim_df.rename(columns={"Image Id(Id-Timestamp)":"ImageFile",
                      "Intervention (Boolean)":"Intervention",
                      "Intervention\n(Boolean)":"Intervention"}, inplace=True)
            try:
                sim_df[["ImageId1","ImageId2"]] = sim_df["ImageId"].str.split("_", expand=True)

                for imageid_col in ["ImageId1","ImageId2"]:
                    sim_df[imageid_col] = sim_df[imageid_col].astype(int)

                sim_df = sim_df.sort_values(["Id","ImageId2"])
            except:
                if "ImageId" not in sim_df.columns:
                    sim_df["ImageId"] = ""
                sim_df = sim_df.sort_values(["Id","ImageId"])
            sim_df = sim_df.reset_index(drop=True)        
        elif not yaml_params.get("USE_METADATA_IMAGE_PATHS", False):
            sim_df["Path"] = f"{self.data_path}/images" 

        return select_trials_with_legacy_labels(sim_df, ids_to_keep)

    def create_data_loader(self, batch_size, train_fraction=0.9):
        return create_trial_data_loaders(
            self.study_df, batch_size, default_trans, non_trans, train_fraction
        )


    def init_model(self, lr=0.0001):
        model = AutoEncoder()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_function = nn.MSELoss()
        hist=[]
        return model, optimizer, loss_function, hist


    def train_model(self, data_loader, model, n_epochs, optimizer, loss_function,
                    hist_loss=None, *, val_data_loader=None):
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
                with torch.no_grad():
                    for inputs, _ in val_data_loader:
                        inputs = inputs.to(device)
                        _, decoded = model(inputs)
                        loss = loss_function(decoded, inputs)
                        hist_loss.append({
                            "Epoch": epoch, "tp": datetime.now(), "loss": loss.item(), "train_valid": "valid"
                        })

        torch.save(model, f'{self.output_dir}/.temp_autoencoder_split_{self.split_number}.pth')
        pd.DataFrame(hist_loss).to_csv(f'{self.output_dir}/.temp_hist_split_{self.split_number}.csv')
        self.model=model
        self.hist_loss=hist_loss
        return model, hist_loss


    @torch.no_grad()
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
            embeddings.append(_emb.detach().numpy())
            errors.append(nn.functional.mse_loss(_res, img).item())

        # Concatenate Results
        all_embeddings = np.concatenate(embeddings, axis=0)
        all_meta_data = pd.DataFrame(meta_data)
        embeddings = pd.DataFrame(all_embeddings, columns=[f"Embedding_{i+1}"for i in range(all_embeddings.shape[1])])
        all_meta_data = all_meta_data.join(embeddings)
        # Create reconstruction error
        all_meta_data["Reconstruction Error"] = errors
        # Save embeddings file
        output_file = Path(self.output_dir) / f"Embeddings_Meta_{self.split_number}.csv"
        pending_file = output_file.with_suffix(".tmp")
        all_meta_data.to_csv(pending_file)
        pending_file.replace(output_file)
        if include_images:
            return np.concatenate(org_images), np.concatenate(res_images), all_meta_data
        return None, None, all_meta_data
