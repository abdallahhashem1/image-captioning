
import json
from collections import Counter

from configuration.config_loader import get_project_path
from src.caption_processor import CaptionProcessor


TRAIN_JSON = get_project_path(
    "Data/Data_30K/train.json"
)


def load_training_captions():

    with open(TRAIN_JSON, "r", encoding="utf-8") as file:
        data = json.load(file)

    captions = []

    for record in data.values():
        captions.extend(record["captions"])

    return captions


def test_caption_processor():

    print("Loading training captions...")

    captions = load_training_captions()

    print("Total captions:", len(captions))

    processor = CaptionProcessor()

    # Build vocabulary using training captions only
    processor.build_vocabulary(captions)

    print("\n--- Vocabulary Information ---")

    print("Vocabulary size:", processor.get_vocabulary_size())
    print("Unique words:", len(processor.word_counts))

    # Display most common words
    print("\nMost common 10 words:")

    for word, count in processor.word_counts.most_common(10):
        print(f"{word}: {count}")

    # Test encoding
    sample_caption = captions[0]

    encoded = processor.encode_caption(sample_caption)

    print("\n--- Encoding Test ---")

    print("Original caption:")
    print(sample_caption)

    print("\nEncoded caption:")
    print(encoded)

    # Test decoding
    decoded = processor.decode_caption(encoded)

    print("\nDecoded caption:")
    print(decoded)

    # Verify encoding and decoding
    expected_tokens = processor.tokenize(sample_caption)

    assert decoded == " ".join(expected_tokens)

    assert encoded[0] == processor.word_to_idx["<start>"]
    assert processor.word_to_idx["<end>"] in encoded

    assert encoded[0] == processor.word_to_idx["<start>"]

    end_idx = encoded.index(processor.word_to_idx["<end>"])

    assert all(
        token == processor.word_to_idx["<pad>"]
        for token in encoded[end_idx + 1:]
    )


    print("\nEncoding and Decoding Test Passed!")
    print("Maximum caption length:",
          processor.get_max_caption_length())

    print("Encoded length:", len(encoded))
    print("Encoded caption:", encoded)


if __name__ == "__main__":
    test_caption_processor()
