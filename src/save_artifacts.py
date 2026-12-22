
import json

from src.vocabulary import Vocabulary
from configuration.config_loader import get_project_path


def save_preprocessing_artifacts(
    vocab,
    max_caption_length,
    train_images,
    val_images,
    test_images,
    split_config
):
    # Create artifacts directory
    artifacts_dir = get_project_path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Prepare artifact data
    artifacts = {
        "vocabulary": {
            "word2idx": vocab.word2idx,
            "idx2word": {
                str(idx): word
                for idx, word in vocab.idx2word.items()
            },
            "min_freq": vocab.min_freq,
            "vocab_size": len(vocab)
        },

        "max_caption_length": max_caption_length,

        "splits": {
            "train": [str(name) for name in train_images],
            "validation": [str(name) for name in val_images],
            "test": [str(name) for name in test_images]
        },

        "split_config": split_config
    }

    # Save artifacts
    output_path = artifacts_dir / "preprocessing_artifacts.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            artifacts,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nArtifacts Saved Successfully!")
    print("Saved path:", output_path)
    print("Vocabulary size:", len(vocab))
    print("Maximum caption length:", max_caption_length)


def load_preprocessing_artifacts():

    artifacts_path = get_project_path(
        "artifacts/preprocessing_artifacts.json"
    )

    if not artifacts_path.exists():
        raise FileNotFoundError(
            "Preprocessing artifacts not found."
        )

    with open(artifacts_path, "r", encoding="utf-8") as file:
        artifacts = json.load(file)

    # Restore vocabulary
    vocab = Vocabulary(
        min_freq=artifacts["vocabulary"]["min_freq"]
    )

    vocab.word2idx = artifacts["vocabulary"]["word2idx"]

    vocab.idx2word = {
        int(idx): word
        for idx, word in artifacts["vocabulary"]["idx2word"].items()
    }

    # Validate vocabulary
    if len(vocab) != artifacts["vocabulary"]["vocab_size"]:
        raise ValueError("Vocabulary size mismatch!")

    if len(vocab.word2idx) != len(vocab.idx2word):
        raise ValueError("Vocabulary mappings have different sizes.")

    max_caption_length = artifacts["max_caption_length"]

    return vocab, max_caption_length, artifacts
