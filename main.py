import torch
from torch.utils.data import DataLoader

from src.dataset import FlickrDataset
from src.feature_extractor import ResNetFeatureExtractor
from src.image_preprocessing import transform, captions_path, images_path

from configuration.config_loader import load_config, get_project_path


# Load configuration
config = load_config()


# Features path
features_path = get_project_path(
    config["dataset"]["features_path"]
)


# Custom Collate Function
def collate_fn(batch):

    images = []
    captions = []

    for image, image_captions in batch:
        images.append(image)
        captions.append(image_captions)

    images = torch.stack(images)

    return images, captions


# Create Dataset
dataset = FlickrDataset(
    captions_file=captions_path,
    images_dir=images_path,
    transform=transform
)


# Create DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=config["dataloader"]["batch_size"],
    shuffle=True,
    num_workers=config["dataloader"]["num_workers"],
    collate_fn=collate_fn
)


def test_feature():

    # Load saved features
    data = torch.load(
        features_path,
        map_location="cpu",
        weights_only=True
    )

    # Access stored data
    features = data["features"]
    image_names = data["image_names"]

    print("Features shape:", features.shape)
    print("Number of image names:", len(image_names))

    print("\nFirst image name:", image_names[0])
    print("First feature vector shape:", features[0].shape)

    print("\nFirst 10 feature values:")
    print(features[0][:10])


def test_feature_1batch():

    feature_extractor = ResNetFeatureExtractor()

    # Get one batch
    images, captions = next(iter(dataloader))

    # Extract features
    features = feature_extractor.extract_features(images)

    print("Input shape:", images.shape)
    print("Features shape:", features.shape)
    print("Features dtype:", features.dtype)


def test_yml():

    print(config["dataset"])
    print(config["image"])
    print(config["model"])
    print(config["training"])


if __name__ == "__main__":

    test_yml()

    # test_feature()
    # test_feature_1batch()
