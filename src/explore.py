import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
import pandas as pd

from configuration.config_loader import load_config, get_project_path


# Load configuration
config = load_config()

captions_path = get_project_path(config["dataset"]["captions_path"])
images_path = get_project_path(config["dataset"]["images_path"])

def test_data():
    """
    test data captions and image there is 8091 image every image have 5 captions
    Number of Unique Images: 8091
    Number of Unique Captions: 40201
    Images with less than 5 captions: 0
    Images with more than 5 captions: 0
    :return:
    """
    captions_df = pd.read_csv(captions_path)
    print(captions_df.head(10))
    print("\nDataset Shape:")
    print(captions_df.shape)
    print("\nNumber of Unique Images:")
    print(captions_df["image"].nunique())
    print("\nNumber of Unique Captions:")
    print(captions_df["caption"].nunique())
    captions_per_image = captions_df.groupby("image").size()
    print("Captions per image:")
    print(captions_per_image.describe())
    print("\nDistribution:")
    print(captions_per_image.value_counts().sort_index())
    print("\nImages with less than 5 captions:")
    print((captions_per_image < 5).sum())
    print("\nImages with more than 5 captions:")
    print((captions_per_image > 5).sum())

    return


def show_image():

    captions_df = pd.read_csv(captions_path)
    random_index = np.random.randint(0, len(captions_df))
    image_name = captions_df["image"].iloc[random_index]

    image_path = os.path.join(images_path, image_name)

    image = Image.open(image_path)

    captions = captions_df[
        captions_df["image"] == image_name
        ]["caption"].tolist()

    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.axis("off")
    plt.show()

    for i, caption in enumerate(captions, 1):
        print(f"{i}. {caption} {image.size
        }")



if __name__ == "__main__":
    test_data()
    show_image()

# import random
# import pandas as pd
# import matplotlib.pyplot as plt
# from PIL import Image
# from pathlib import Path
#
# DATA_DIR = Path("Data/flickr8k")
#
# # Load captions (Kaggle format: image,caption)
# df = pd.read_csv(DATA_DIR / "captions.txt")
# print(df.head())
# print(f"Total captions: {len(df)}")
# print(f"Unique images: {df['image'].nunique()}")
#
# # Show a random image with its 5 captions
# name = random.choice(df["image"].unique())
# captions = df[df["image"] == name]["caption"].tolist()
#
# img = Image.open(DATA_DIR / "Images" / name)
# plt.imshow(img)
# plt.axis("off")
# plt.title("\n".join(captions), fontsize=8)
# plt.show()
#
# # Caption length stats (important for choosing max length later)
# lengths = df["caption"].str.split().str.len()
# print(lengths.describe())