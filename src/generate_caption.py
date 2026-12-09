
import torch
from PIL import Image

from configuration.config_loader import load_config, get_project_path
from models.decoder import ImageCaptioningDecoder

from src.feature_extractor import ResNetFeatureExtractor
from src.image_preprocessing import transform
from src.save_artifacts import load_preprocessing_artifacts


def load_trained_model(config, vocab, device):

    # Initialize decoder
    model = ImageCaptioningDecoder(
        vocab_size=len(vocab),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"]
    )

    # Load best checkpoint
    checkpoint_path = get_project_path(
        "checkpoints/best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Trained model loaded successfully!")
    print("Checkpoint epoch:", checkpoint["epoch"])

    return model


def generate_caption(image_path, model, feature_extractor, vocab, max_length, device):

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Apply image preprocessing
    image_tensor = transform(image).unsqueeze(0)

    # Extract image features
    with torch.no_grad():
        image_features = feature_extractor.extract_features(
            image_tensor
        )

        image_features = image_features.to(device)

    # Get special token indices
    start_idx = vocab.word2idx["<start>"]
    end_idx = vocab.word2idx["<end>"]

    # Initialize caption with start token
    generated_tokens = [start_idx]

    # Generate caption using Greedy Search
    for _ in range(max_length - 1):

        captions = torch.tensor(
            [generated_tokens],
            dtype=torch.long,
            device=device
        )

        with torch.no_grad():
            outputs = model(image_features, captions)

        # Get predictions for the last time step
        predictions = outputs[:, -1, :]

        # Select the word with the highest probability
        predicted_idx = predictions.argmax(dim=-1).item()

        # Stop if end token is generated
        if predicted_idx == end_idx:
            break

        generated_tokens.append(predicted_idx)

    # Convert token indices into words
    caption = vocab.decode(generated_tokens)

    return caption


def main():

    # Load configuration
    config = load_config()

    # Load preprocessing artifacts
    vocab, max_caption_length, artifacts = load_preprocessing_artifacts()

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load trained model
    model = load_trained_model(
        config=config,
        vocab=vocab,
        device=device
    )

    # Initialize feature extractor
    feature_extractor = ResNetFeatureExtractor()

    # Test image path
    image_path = get_project_path(
        "Data/images_to_test/man$woman.jpg"
    )

    # Generate caption
    caption = generate_caption(
        image_path=image_path,
        model=model,
        feature_extractor=feature_extractor,
        vocab=vocab,
        max_length=max_caption_length,
        device=device
    )

    print("\nGenerated Caption:")
    print(caption)


if __name__ == "__main__":
    main()
