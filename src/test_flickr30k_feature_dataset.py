
import torch

from configuration.config_loader import (
    load_config,
    get_project_path
)

from src.caption_processor import CaptionProcessor
from src.flickr30k_feature_dataset import Flickr30kFeatureDataset
from src.test_caption_processor import load_training_captions


def test_feature_dataset():

    config = load_config("config_flickr30k.yaml")

    # Build vocabulary using training captions
    captions = load_training_captions()

    processor = CaptionProcessor()
    processor.build_vocabulary(captions)

    # Dataset paths
    train_json = get_project_path(
        config["split"]["train_path"]
    )

    features_path = get_project_path(
        config["dataset"]["features_path"]
    )

    # Create dataset
    dataset = Flickr30kFeatureDataset(
        annotations_file=train_json,
        features_file=features_path,
        processor=processor
    )

    print("\n--- Dataset Test ---")

    print("Dataset size:", len(dataset))

    # Retrieve one sample
    image_feature, encoded_caption = dataset[0]

    print("Image feature shape:", image_feature.shape)
    print("Encoded caption shape:", encoded_caption.shape)

    print("Image feature dtype:", image_feature.dtype)
    print("Caption dtype:", encoded_caption.dtype)

    # Validate sample
    assert image_feature.shape == (2048,)
    assert encoded_caption.shape == (80,)

    assert image_feature.dtype == torch.float32
    assert encoded_caption.dtype == torch.long

    # Test all five captions of the first image
    print("\n--- First Image Captions ---")

    for idx in range(5):

        feature, caption = dataset[idx]

        print(f"Caption {idx + 1}:")
        print(processor.decode_caption(caption.tolist()))

        assert torch.equal(feature, dataset[0][0])

    print("\nFeature Dataset Test Passed!")


if __name__ == "__main__":
    test_feature_dataset()
