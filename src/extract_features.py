
import torch
from torch.utils.data import DataLoader

from dataset import FlickrDataset
from image_preprocessing import transform, captions_path, images_path
from feature_extractor import ResNetFeatureExtractor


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
        batch_size=16,
        shuffle=False,
        num_workers=0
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

    torch.save(data, r"C:\Users\Abdullah\PyCharmMiscProject\image-captioning\features\flickr8k_features.pt")

    print("\nFeature extraction completed!")
    print("Features shape:", all_features.shape)


if __name__ == "__main__":
    extract_all_features()
