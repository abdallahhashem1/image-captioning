
import json
from torch.utils.data import DataLoader

from configuration.config_loader import (
    load_config,
    get_project_path
)

from src.caption_processor import CaptionProcessor
from src.flickr30k_feature_dataset import Flickr30kFeatureDataset


def load_training_captions(train_json):

    with open(train_json, "r", encoding="utf-8") as file:
        data = json.load(file)

    captions = []

    for record in data.values():
        captions.extend(record["captions"])

    return captions


def create_dataloaders():

    # Load configuration
    config = load_config("config_flickr30k.yaml")

    # Dataset paths
    train_json = get_project_path(
        config["split"]["train_path"]
    )

    val_json = get_project_path(
        config["split"]["val_path"]
    )

    test_json = get_project_path(
        config["split"]["test_path"]
    )

    features_path = get_project_path(
        config["dataset"]["features_path"]
    )

    # Build vocabulary using training captions only
    train_captions = load_training_captions(train_json)

    processor = CaptionProcessor()
    processor.build_vocabulary(train_captions)

    # Create datasets
    train_dataset = Flickr30kFeatureDataset(
        annotations_file=train_json,
        features_file=features_path,
        processor=processor
    )

    val_dataset = Flickr30kFeatureDataset(
        annotations_file=val_json,
        features_file=features_path,
        processor=processor
    )

    test_dataset = Flickr30kFeatureDataset(
        annotations_file=test_json,
        features_file=features_path,
        processor=processor
    )

    # DataLoader configuration
    batch_size = config["dataloader"]["batch_size"]
    num_workers = config["dataloader"]["num_workers"]

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, processor


if __name__ == "__main__":

    train_loader, val_loader, test_loader, processor = (
        create_dataloaders()
    )

    print("\n--- DataLoader Information ---")

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    # Test one training batch
    features, captions = next(iter(train_loader))

    print("\n--- Batch Test ---")

    print("Features shape:", features.shape)
    print("Captions shape:", captions.shape)

    print("Features dtype:", features.dtype)
    print("Captions dtype:", captions.dtype)

    print("\nDataLoader creation completed!")
