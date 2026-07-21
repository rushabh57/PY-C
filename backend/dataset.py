"""
dataset.py
----------
Expects a metadata CSV + an images directory. This works directly with
PlantNet-300K after a light reshape (see prepare_plantnet.py), or with
any dataset you organize the same way.

metadata.csv columns:
    filename, species_id, species_name, organ, split
        organ  in {leaf, flower, fruit, bark}
        split  in {train, val, test}

images_dir/<filename> must exist for every row.
"""

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class PlantOrganDataset(Dataset):
    def __init__(self, csv_path: str, images_dir: str, split: str, transform=None,
                 label_map: dict | None = None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform

        # Build a stable species_id -> class_index map, shared across splits.
        if label_map is None:
            species_ids = sorted(df["species_id"].unique())
            self.label_map = {sid: i for i, sid in enumerate(species_ids)}
        else:
            self.label_map = label_map

        self.idx_to_species = {v: k for k, v in self.label_map.items()}
        # species_id -> display name, for readable output later
        self.species_names = (
            df.drop_duplicates("species_id").set_index("species_id")["species_name"].to_dict()
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, row["filename"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_map[row["species_id"]]
        organ = row["organ"]
        return image, label, organ

    @property
    def num_classes(self):
        return len(self.label_map)