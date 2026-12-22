
import torch
from torch.utils.data import DataLoader

from src.flickr30k_dataset import Flickr30kDataset
from src.image_preprocessing import get_image_transform
from src.feature_extractor import ResNetFeatureExtractor

from configuration.config_loader import load_config, get_project_path


config = load_config("config_flickr30k.yaml")

DATA_DIR = get_project_path("Data/Data_30K")
IMAGE_DIR = DATA_DIR / "flickr30k-images"

OUTPUT_PATH = get_project_path(
    config["dataset"]["features_path"]
)

BATCH_SIZE = config["dataloader"]["batch_size"]

transform = get_image_transform("config_flickr30k.yaml")

SPLITS = {
    "train": DATA_DIR / "train.json",
    "validation": DATA_DIR / "val.json",
    "test": DATA_DIR / "test.json"
}


def extract_all_features():

    extractor = ResNetFeatureExtractor()

    all_features = []
    all_image_names = []

    for split_name, annotations_file in SPLITS.items():

        print(f"\nProcessing {split_name} split...")

        dataset = Flickr30kDataset(
            annotations_file=annotations_file,
            images_dir=IMAGE_DIR,
            transform=transform
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=config["dataloader"]["num_workers"]
        )

        split_features = []

        for batch_idx, (images, captions) in enumerate(loader):

            features = extractor.extract_features(images)

            split_features.append(features.cpu())

            print(
                f"Processed batch {batch_idx + 1}/{len(loader)}"
            )

        split_features = torch.cat(split_features, dim=0)

        all_features.append(split_features)
        all_image_names.extend(dataset.image_names)

        print(
            f"{split_name} features shape: "
            f"{split_features.shape}"
        )

    # Combine all splits
    all_features = torch.cat(all_features, dim=0)

    # Validate extracted features
    if all_features.shape != (len(all_image_names), config["image"]["feature_dim"]):
        raise ValueError("Feature shape validation failed.")

    if len(all_image_names) != len(set(all_image_names)):
        raise ValueError("Duplicate image names detected.")

    if not torch.isfinite(all_features).all():
        raise ValueError("Non-finite feature values detected.")

    # Save features
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "features": all_features,
            "image_names": all_image_names
        },
        OUTPUT_PATH
    )

    print("\nFeature Extraction Completed!")
    print("Features shape:", all_features.shape)
    print("Number of images:", len(all_image_names))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    extract_all_features()
