
import torch
from torchvision import transforms
from PIL import Image
import os
import pandas as pd

# Paths
captions_path = r"C:\Users\Abdullah\PyCharmMiscProject\image-captioning\Data\flickr8k\captions.txt"

images_path = r"C:\Users\Abdullah\PyCharmMiscProject\image-captioning\Data\flickr8k\Images"

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def process_images():

    captions_df = pd.read_csv(captions_path)

    # Select 4 unique images
    image_names = captions_df["image"].drop_duplicates().sample(
        n=4,
        random_state=42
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
