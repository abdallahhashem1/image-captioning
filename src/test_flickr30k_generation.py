
import json
import torch

from configuration.config_loader import load_config, get_project_path
from src.generate_flickr30k import load_caption_model, generate_caption


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    config = load_config("config_flickr30k.yaml")

    # Load model and vocabulary
    model, word_to_idx, idx_to_word, max_length = load_caption_model(device)

    # Load image features
    features_path = get_project_path(
        config["dataset"]["features_path"]
    )

    feature_data = torch.load(
        features_path,
        map_location="cpu",
        weights_only=False
    )

    features = feature_data["features"]
    image_names = feature_data["image_names"]

    # Build filename-to-feature mapping
    image_to_idx = {
        filename: idx
        for idx, filename in enumerate(image_names)
    }

    # Load test annotations
    test_path = get_project_path(config["split"]["test_path"])

    with open(test_path, "r", encoding="utf-8") as file:
        test_data = json.load(file)

    # Select the first test image
    sample = next(iter(test_data.values()))

    filename = sample["filename"]
    ground_truth_captions = sample["captions"]

    # Get image feature
    feature_idx = image_to_idx[filename]
    image_feature = features[feature_idx]

    # Generate caption
    generated_caption = generate_caption(
        model=model,
        image_feature=image_feature,
        word_to_idx=word_to_idx,
        idx_to_word=idx_to_word,
        max_length=max_length,
        device=device
    )

    print("\n" + "=" * 60)
    print("FLICKR30K CAPTION GENERATION TEST")
    print("=" * 60)

    print("\nImage:", filename)

    print("\nGround Truth Captions:")
    for i, caption in enumerate(ground_truth_captions, start=1):
        print(f"{i}. {caption}")

    print("\nGenerated Caption:")
    print(generated_caption)

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
