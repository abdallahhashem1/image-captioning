
import json
import random
from pathlib import Path

import torch

from configuration.config_loader import load_config, get_project_path
from src.generate_flickr30k import load_caption_model, generate_caption


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    config = load_config("config_flickr30k.yaml")

    # Load trained model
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

    image_to_idx = {
        filename: idx
        for idx, filename in enumerate(image_names)
    }

    # Load test annotations
    test_path = get_project_path(
        config["split"]["test_path"]
    )

    with open(test_path, "r", encoding="utf-8") as file:
        test_data = json.load(file)

    test_samples = list(test_data.values())

    # Select 20 reproducible random samples
    random.seed(42)
    selected_samples = random.sample(
        test_samples,
        min(20, len(test_samples))
    )

    results = []

    print("\n" + "=" * 70)
    print("FLICKR30K GENERATION EVALUATION")
    print("=" * 70)

    for index, sample in enumerate(selected_samples, start=1):
        filename = sample["filename"]
        ground_truth = sample["captions"]

        if filename not in image_to_idx:
            print(f"Skipping missing feature: {filename}")
            continue

        feature_idx = image_to_idx[filename]
        image_feature = features[feature_idx]

        generated_caption = generate_caption(
            model=model,
            image_feature=image_feature,
            word_to_idx=word_to_idx,
            idx_to_word=idx_to_word,
            max_length=max_length,
            device=device
        )

        word_count = len(generated_caption.split())

        result = {
            "filename": filename,
            "generated_caption": generated_caption,
            "ground_truth": ground_truth,
            "generated_word_count": word_count
        }

        results.append(result)

        print(f"\n[{index}/20] Image: {filename}")

        print("\nGround Truth:")
        for i, caption in enumerate(ground_truth, start=1):
            print(f"  {i}. {caption}")

        print("\nGenerated:")
        print(f"  {generated_caption}")

        print(f"\nGenerated Word Count: {word_count}")
        print("-" * 70)

    # Save evaluation results
    output_dir = get_project_path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "flickr30k_generation_samples.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print("Images evaluated:", len(results))

    if results:
        average_length = sum(
            item["generated_word_count"] for item in results
        ) / len(results)

        print(f"Average generated caption length: {average_length:.2f} words")

    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
