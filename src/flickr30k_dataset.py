
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class Flickr30kDataset(Dataset):

    def __init__(self, annotations_file, images_dir, transform=None):

        self.images_dir = Path(images_dir)
        self.transform = transform

        with open(annotations_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.records = list(data.values())

        self.image_names = [
            record["filename"] for record in self.records
        ]

        if len(self.image_names) != len(set(self.image_names)):
            raise ValueError("Duplicate image filenames detected.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):

        record = self.records[idx]

        image_name = record["filename"]
        captions = record["captions"]

        image_path = self.images_dir / image_name

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, captions
