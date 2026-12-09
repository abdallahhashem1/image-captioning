
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from configuration.config_loader import load_config, get_project_path
from src.text_preprocessing import clean_caption
from src.vocabulary import Vocabulary
from src.caption_dataset import CaptionDataset
from src.save_artifacts import (
    save_preprocessing_artifacts,
    load_preprocessing_artifacts
)

# ==========================================
# 1. Load Configuration
# ==========================================

config = load_config()

captions_path = get_project_path(
    config["dataset"]["captions_path"]
)

features_path = get_project_path(
    config["dataset"]["spatial_features_path"]
)


# ==========================================
# 2. Load Captions Dataset
# ==========================================

def load_captions():

    df = pd.read_csv(captions_path)

    required_columns = {"image", "caption"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Captions file must contain image and caption columns."
        )

    print("Total caption rows:", len(df))
    print("Total unique images:", df["image"].nunique())

    return df


# ==========================================
# 3. Split Dataset
# ==========================================

def split_dataset(image_names):

    random_seed = config["split"]["random_seed"]

    train_ratio = config["split"]["train_ratio"]
    val_ratio = config["split"]["val_ratio"]
    test_ratio = config["split"]["test_ratio"]

    # Validate split ratios
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("Split ratios must sum to 1.")

    # Split training set from remaining data
    train_images, remaining_images = train_test_split(
        image_names,
        train_size=train_ratio,
        random_state=random_seed
    )

    # Calculate validation ratio within remaining data
    val_split_ratio = val_ratio / (val_ratio + test_ratio)

    # Split remaining data into validation and test sets
    val_images, test_images = train_test_split(
        remaining_images,
        train_size=val_split_ratio,
        random_state=random_seed
    )

    print("\nDataset Splitting:")
    print("Training images:", len(train_images))
    print("Validation images:", len(val_images))
    print("Testing images:", len(test_images))

    # Check for data leakage
    train_set = set(train_images)
    val_set = set(val_images)
    test_set = set(test_images)

    print("\nOverlap Checking:")
    print("Train & Validation:", len(train_set & val_set))
    print("Train & Test:", len(train_set & test_set))
    print("Validation & Test:", len(val_set & test_set))

    print(
        "Total unique images:",
        len(train_set | val_set | test_set)
    )

    return train_images, val_images, test_images


# ==========================================
# 4. Group Captions by Image
# ==========================================

def get_captions_for_split(df, image_names):

    # Filter captions belonging to selected images
    split_df = df[df["image"].isin(image_names)]

    # Group captions by image name
    captions_by_image = (
        split_df.groupby("image")["caption"]
        .apply(list)
        .to_dict()
    )

    return captions_by_image


# ==========================================
# 5. Load Extracted Image Features
# ==========================================

def load_image_features():

    features_data = torch.load(
        features_path,
        map_location="cpu",
        weights_only=True
    )

    features = features_data["features"]
    feature_image_names = features_data["image_names"]

    # Validate feature data
    if len(feature_image_names) != features.shape[0]:
        raise ValueError(
            "Number of image names does not match feature count."
        )

    if len(set(feature_image_names)) != len(feature_image_names):
        raise ValueError(
            "Duplicate image names found in feature file."
        )

    # Create image name to feature index mapping
    image_to_idx = {
        image_name: idx
        for idx, image_name in enumerate(feature_image_names)
    }

    print("\nFeature Information:")
    print("Features shape:", features.shape)
    print("Number of image names:", len(feature_image_names))

    return features, image_to_idx


# ==========================================
# 6. Validate Image Features
# ==========================================

def validate_image_features(image_names, image_to_idx):

    missing_images = [
        image_name
        for image_name in image_names
        if image_name not in image_to_idx
    ]

    if missing_images:
        raise ValueError(
            f"Missing features for {len(missing_images)} images."
        )

    print("Feature validation: Passed")


# ==========================================
# 7. Build Training Vocabulary
# ==========================================

def build_training_vocabulary(train_captions):

    # Clean training captions only
    cleaned_train_captions = []

    for captions in train_captions.values():

        for caption in captions:

            cleaned_caption = clean_caption(caption)

            cleaned_train_captions.append(cleaned_caption)

    # Build vocabulary using training captions only
    vocab = Vocabulary(min_freq=5)

    vocab.build_vocabulary(cleaned_train_captions)

    print("\nVocabulary Information:")
    print("Number of training captions:", len(cleaned_train_captions))
    print("Vocabulary size:", len(vocab))

    return vocab, cleaned_train_captions


# ==========================================
# 8. Get Maximum Caption Length
# ==========================================

def get_max_caption_length(cleaned_captions):

    if not cleaned_captions:
        raise ValueError("No training captions found.")

    caption_lengths = [
        len(caption.split())
        for caption in cleaned_captions
    ]

    max_words = max(caption_lengths)

    # Add start and end tokens
    max_length = max_words + 2

    print("\nCaption Length Information:")
    print("Maximum words:", max_words)
    print("Maximum sequence length:", max_length)

    return max_length


# ==========================================
# 9. Create Training Dataset
# ==========================================

def create_training_dataset(
    train_captions,
    features,
    image_to_idx,
    vocab,
    max_length
):

    train_dataset = CaptionDataset(
        captions_by_image=train_captions,
        features=features,
        image_to_idx=image_to_idx,
        vocab=vocab,
        max_length=max_length
    )

    print("\nDataset Information:")
    print("Training dataset size:", len(train_dataset))

    return train_dataset


# ==========================================
# 10. Create Training DataLoader
# ==========================================

def create_training_loader(train_dataset):

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config["dataloader"]["batch_size"],
        shuffle=True,
        num_workers=config["dataloader"]["num_workers"]
    )

    return train_loader


# ==========================================
# 11. Test DataLoader
# ==========================================

def test_dataloader(train_loader):

    images, captions_input, captions_target = next(
        iter(train_loader)
    )

    print("\nDataLoader Testing:")
    print("Images shape:", images.shape)
    print("Captions input shape:", captions_input.shape)
    print("Captions target shape:", captions_target.shape)




def create_evaluation_dataset(
    captions_by_image,
    features,
    image_to_idx,
    vocab,
    max_length,
    split_name
):

    dataset = CaptionDataset(
        captions_by_image=captions_by_image,
        features=features,
        image_to_idx=image_to_idx,
        vocab=vocab,
        max_length=max_length
    )

    print(f"{split_name} dataset size:", len(dataset))

    return dataset

def create_evaluation_loader(dataset):

    loader = DataLoader(
        dataset=dataset,
        batch_size=config["dataloader"]["batch_size"],
        shuffle=False,
        num_workers=config["dataloader"]["num_workers"]
    )

    return loader



# ==========================================
# 12. Main Execution
# ==========================================


def prepare_data():

    # Load captions
    df = load_captions()

    # Get unique image names
    image_names = df["image"].unique()

    # Split images
    train_images, val_images, test_images = split_dataset(
        image_names
    )

    # Group captions by image
    train_captions = get_captions_for_split(
        df, train_images
    )

    val_captions = get_captions_for_split(
        df, val_images
    )

    test_captions = get_captions_for_split(
        df, test_images
    )

    print("\nCaption Groups:")
    print("Train:", len(train_captions))
    print("Validation:", len(val_captions))
    print("Test:", len(test_captions))

    # Load extracted image features
    features, image_to_idx = load_image_features()

    # Validate image features
    validate_image_features(
        image_names,
        image_to_idx
    )

    # Build vocabulary using training captions
    vocab, cleaned_train_captions = build_training_vocabulary(
        train_captions
    )

    # Get maximum caption length
    max_caption_length = get_max_caption_length(
        cleaned_train_captions
    )

    # Create training dataset
    train_dataset = create_training_dataset(
        train_captions,
        features,
        image_to_idx,
        vocab,
        max_caption_length
    )

    # Create training DataLoader
    train_loader = create_training_loader(train_dataset)

    # Create validation dataset
    val_dataset = create_evaluation_dataset(
        captions_by_image=val_captions,
        features=features,
        image_to_idx=image_to_idx,
        vocab=vocab,
        max_length=max_caption_length,
        split_name="Validation"
    )

    # Create test dataset
    test_dataset = create_evaluation_dataset(
        captions_by_image=test_captions,
        features=features,
        image_to_idx=image_to_idx,
        vocab=vocab,
        max_length=max_caption_length,
        split_name="Test"
    )

    # Create evaluation DataLoaders
    val_loader = create_evaluation_loader(val_dataset)
    test_loader = create_evaluation_loader(test_dataset)

    # Test training DataLoader
    test_dataloader(train_loader)

    # Save preprocessing artifacts
    save_preprocessing_artifacts(
        vocab=vocab,
        max_caption_length=max_caption_length,
        train_images=train_images,
        val_images=val_images,
        test_images=test_images
    )

    # Verify saved artifacts
    loaded_vocab, loaded_max_length, artifacts = (
        load_preprocessing_artifacts()
    )

    print("\nLoading Test:")
    print("Vocabulary size:", len(loaded_vocab))
    print("Maximum length:", loaded_max_length)
    print(
        "Word mapping:",
        vocab.word2idx == loaded_vocab.word2idx
    )
    print(
        "Index mapping:",
        vocab.idx2word == loaded_vocab.idx2word
    )

    # Return all required components
    return (
        train_loader,
        val_loader,
        test_loader,
        vocab,
        max_caption_length
    )


if __name__ == "__main__":

    prepare_data()
