

import torch
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
from configuration.config_loader import load_config, get_project_path


# Load configuration
config = load_config()


# Dataset paths
captions_path = get_project_path(
    config["dataset"]["captions_path"]
)

images_path = get_project_path(
    config["dataset"]["images_path"]
)

# Image configuration
image_size = config["image"]["size"]
mean = config["image"]["mean"]
std = config["image"]["std"]


# Image transformations
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=mean,
        std=std
    )
])


def process_images():

    captions_df = pd.read_csv(captions_path)

    # Select 4 unique images
    image_names = captions_df["image"].drop_duplicates().sample(
        n=4,
        random_state=config["split"]["random_seed"]
    )

    image_tensors = []

    for image_name in image_names:

        image_path = os.path.join(images_path, image_name)

        img = Image.open(image_path).convert("RGB")
        img_tensor = transform(img)

        image_tensors.append(img_tensor)

    # Combine individual tensors into one batch
    batch_tensor = torch.stack(image_tensors)

    print("Batch shape:", batch_tensor.shape)
    print("Batch dtype:", batch_tensor.dtype)


if __name__ == "__main__":
    process_images()
