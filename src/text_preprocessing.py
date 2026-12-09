
import pandas as pd
import re

from configuration.config_loader import load_config, get_project_path


# Load configuration
config = load_config()

captions_path = get_project_path(
    config["dataset"]["captions_path"]
)


def statistics_of_captions():

    # Load captions
    df = pd.read_csv(captions_path)

    # Display sample captions
    for i in range(10):
        print(f"{i + 1}. {df['caption'].iloc[i]}")

    # Calculate caption lengths
    caption_lengths = df["caption"].apply(
        lambda caption: len(caption.split())
    )

    print("\nCaption Length Statistics:")
    print(caption_lengths.describe())


def clean_caption(caption):

    caption = caption.lower()

    # Remove punctuation
    caption = re.sub(r"[^\w\s]", "", caption)

    # Remove extra whitespace
    caption = re.sub(r"\s+", " ", caption).strip()

    return caption


def tokenize_caption(caption):

    # Split caption into words
    tokens = caption.split()

    return tokens


def test_functions():

    statistics_of_captions()

    sample = "A Little DOG is running, in the Grass!"

    cleaned = clean_caption(sample)
    tokens = tokenize_caption(cleaned)

    print("\nOriginal:", sample)
    print("Cleaned:", cleaned)
    print("Tokens:", tokens)
    print("Number of tokens:", len(tokens))


if __name__ == "__main__":

    test_functions()
