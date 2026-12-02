
import torch
from torch.utils.data import DataLoader
from dataset import FlickrDataset
from image_preprocessing import transform, captions_path, images_path
from feature_extractor import ResNetFeatureExtractor

from configuration.config_loader import load_config, get_project_path


# Load configuration
config = load_config()


# Features output path
features_path = get_project_path(
    config["dataset"]["features_path"]
)


def extract_all_features():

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
        shuffle=False,
        num_workers=config["dataloader"]["num_workers"]
    )

    # Initialize ResNet50
    feature_extractor = ResNetFeatureExtractor()

    all_features = []

    # Extract features
    for batch_idx, (images, captions) in enumerate(dataloader):

        features = feature_extractor.extract_features(images)

        # Move features to CPU
        all_features.append(features.cpu())

        print(
            f"Processed batch {batch_idx + 1}/{len(dataloader)}"
        )

    # Combine all batches
    all_features = torch.cat(all_features, dim=0)

    # Save features and image names
    data = {
        "features": all_features,
        "image_names": list(dataset.image_names)
    }

    # Create output directory if it does not exist
    features_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(data, features_path)

    print("\nFeature extraction completed!")
    print("Features shape:", all_features.shape)
    print("Saved to:", features_path)


if __name__ == "__main__":
    # extract_all_features()
    print("Captions path:", captions_path)
    print("Images path:", images_path)
    print("Features path:", features_path)
    print("Batch size:", config["dataloader"]["batch_size"])
    print("Num workers:", config["dataloader"]["num_workers"])