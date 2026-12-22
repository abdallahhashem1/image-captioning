
import torch
from configuration.config_loader import get_project_path


FEATURES_PATH = get_project_path(
    "features/flickr30k_features.pt"
)


def test_features():

    print("Loading extracted features...")

    data = torch.load(
        FEATURES_PATH,
        map_location="cpu",
        weights_only=True
    )

    features = data["features"]
    image_names = data["image_names"]

    print("\n--- Feature Integrity Check ---")

    # Check feature shape
    print("Features shape:", features.shape)
    assert features.shape == (31014, 2048)

    # Check image names count
    print("Image names:", len(image_names))
    assert len(image_names) == 31014

    # Check duplicate image names
    duplicates = len(image_names) - len(set(image_names))
    print("Duplicate image names:", duplicates)
    assert duplicates == 0

    # Check NaN and Inf values
    print("All features finite:", torch.isfinite(features).all().item())
    assert torch.isfinite(features).all()

    # Check feature dtype
    print("Feature dtype:", features.dtype)
    assert features.dtype == torch.float32

    print("\nFeature Integrity Check Passed!")


if __name__ == "__main__":
    test_features()
