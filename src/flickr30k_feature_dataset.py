
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class Flickr30kFeatureDataset(Dataset):

    def __init__(
        self,
        annotations_file,
        features_file,
        processor
    ):

        # Load annotations
        with open(annotations_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.records = list(data.values())

        # Load extracted image features
        feature_data = torch.load(
            features_file,
            map_location="cpu",
            weights_only=True
        )

        self.features = feature_data["features"]
        self.image_names = feature_data["image_names"]

        # Create image-to-feature mapping
        self.image_to_idx = {
            image_name: idx
            for idx, image_name in enumerate(self.image_names)
        }

        # Validate image-feature alignment
        for record in self.records:

            image_name = record["filename"]

            if image_name not in self.image_to_idx:
                raise ValueError(
                    f"Feature not found for image: {image_name}"
                )

        self.processor = processor

        # Flatten image-caption pairs
        self.samples = []

        for record in self.records:

            image_name = record["filename"]

            for caption in record["captions"]:

                self.samples.append({
                    "image_name": image_name,
                    "caption": caption
                })

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        sample = self.samples[idx]

        image_name = sample["image_name"]
        caption = sample["caption"]

        # Retrieve corresponding image feature
        feature_idx = self.image_to_idx[image_name]
        image_feature = self.features[feature_idx]

        # Encode caption
        encoded_caption = self.processor.encode_caption(caption)

        encoded_caption = torch.tensor(
            encoded_caption,
            dtype=torch.long
        )

        return image_feature, encoded_caption
