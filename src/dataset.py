
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import os



class FlickrDataset(Dataset):
    def __init__(self, captions_file , images_dir , transform=None):

        self.captions_df = pd.read_csv(captions_file)
        self.images_dir = images_dir
        self.transform = transform

        self.image_names = self.captions_df["image"].unique()

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]

        captions = self.captions_df[
            self.captions_df["image"] == image_name
            ]["caption"].tolist()

        image_path = os.path.join(self.images_dir, image_name)

        image = Image.open(image_path).convert("RGB")

        # Apply image transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, captions


