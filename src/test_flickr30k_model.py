
import torch

from configuration.config_loader import load_config
from src.flickr30k_dataloader import create_dataloaders
from models.decoder import ImageCaptioningDecoder


def test_flickr30k_model():

    # Load configuration
    config = load_config("config_flickr30k.yaml")

    # Create DataLoaders and vocabulary
    train_loader, val_loader, test_loader, processor = (
        create_dataloaders()
    )

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Build model
    model = ImageCaptioningDecoder(
        vocab_size=processor.get_vocabulary_size(),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"]
    )

    model = model.to(device)
    model.eval()

    # Get one batch
    image_features, captions = next(iter(train_loader))

    image_features = image_features.to(device)
    captions = captions.to(device)

    # Teacher Forcing input
    captions_input = captions[:, :-1]

    print("\n--- Input Information ---")

    print("Image features:", image_features.shape)
    print("Captions:", captions.shape)
    print("Captions input:", captions_input.shape)

    # Forward pass
    with torch.no_grad():

        outputs = model(
            image_features,
            captions_input
        )

    print("\n--- Model Output ---")

    print("Output shape:", outputs.shape)
    print("Output dtype:", outputs.dtype)

    # Expected output shape
    expected_shape = (
        image_features.size(0),
        captions_input.size(1),
        processor.get_vocabulary_size()
    )

    print("Expected shape:", expected_shape)

    assert outputs.shape == expected_shape

    # Check numerical stability
    assert torch.isfinite(outputs).all()

    # Check model configuration
    print("\n--- Model Configuration ---")

    print("Vocabulary size:", processor.get_vocabulary_size())
    print("Embedding dimension:", config["model"]["embedding_dim"])
    print("Hidden dimension:", config["model"]["hidden_dim"])
    print("LSTM layers:", config["model"]["num_layers"])

    print("\nFlickr30k Model Forward Pass Test Passed!")


if __name__ == "__main__":
    test_flickr30k_model()
