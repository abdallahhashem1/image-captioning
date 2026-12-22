
import torch
import torch.nn as nn

from pathlib import Path
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

from configuration.config_loader import load_config
from src.image_preprocessing import get_image_transform
from src.generate_flickr30k import load_caption_model, generate_caption


def load_image_encoder(device):
    """
    Load pretrained ResNet50 as a feature extractor.
    Output feature dimension: 2048.
    """

    weights = ResNet50_Weights.DEFAULT

    encoder = resnet50(weights=weights)

    # Remove the classification layer
    encoder.fc = nn.Identity()

    # Freeze all parameters
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    encoder = encoder.to(device)
    encoder.eval()

    return encoder


def extract_image_feature(image_path, encoder, transform, device):
    """
    Load an image and extract its 2048-dimensional feature vector.
    """

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        image_feature = encoder(image_tensor)

    return image_feature.squeeze(0).cpu()


def main():

    print("\n" + "=" * 60)
    print("FLICKR30K IMAGE CAPTION GENERATOR")
    print("=" * 60)

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    # Load configuration
    config = load_config("config_flickr30k.yaml")

    # Load image preprocessing
    transform = get_image_transform("config_flickr30k.yaml")

    # Load trained decoder and vocabulary
    print("\nLoading trained decoder...")

    decoder, word_to_idx, idx_to_word, max_length = (
        load_caption_model(device)
    )

    print("Decoder loaded successfully!")

    # Load ResNet50 encoder
    print("\nLoading ResNet50 encoder...")

    encoder = load_image_encoder(device)

    print("Encoder loaded successfully!")

    print("\nModel is ready!")
    print("\nEnter an image path to generate its caption.")
    print("Type 'q' to exit.")

    print("\n" + "=" * 60)

    while True:

        image_input = input("\nImage path: ").strip()

        # Exit condition
        if image_input.lower() in ["q", "quit", "exit"]:
            print("\nExiting Caption Generator...")
            break

        # Remove surrounding quotes
        image_input = image_input.strip('"').strip("'")

        image_path = Path(image_input).expanduser()

        # Check image existence
        if not image_path.is_file():
            print("\nError: Image file not found.")
            continue

        try:

            print("\nProcessing image...")

            # Extract image features
            image_feature = extract_image_feature(
                image_path=image_path,
                encoder=encoder,
                transform=transform,
                device=device
            )

            # Generate caption
            caption = generate_caption(
                model=decoder,
                image_feature=image_feature,
                word_to_idx=word_to_idx,
                idx_to_word=idx_to_word,
                max_length=max_length,
                device=device
            )

            # Display result
            print("\n" + "-" * 60)
            print("Image:", image_path.name)
            print("\nGenerated Caption:")
            print(caption)
            print("-" * 60)

        except Exception as error:
            print("\nError processing image:")
            print(error)


if __name__ == "__main__":
    main()
