
import torch
from torch.utils.data import Dataset

from src.text_preprocessing import clean_caption


class CaptionDataset(Dataset):

    def __init__(
        self,
        captions_by_image,
        features,
        image_to_idx,
        vocab,
        max_length
    ):

        self.features = features
        self.samples = []

        # Prepare image-caption pairs
        for image_name, captions in captions_by_image.items():

            if image_name not in image_to_idx:
                raise KeyError(
                    f"Features not found for image: {image_name}"
                )

            feature_idx = image_to_idx[image_name]

            for caption in captions:

                # Clean caption
                cleaned_caption = clean_caption(caption)

                # Encode caption
                encoded_caption = vocab.encode(cleaned_caption)

                # Apply padding or truncation
                encoded_caption = vocab.pad_sequence(
                    encoded_caption,
                    max_length
                )

                # Store prepared sample
                self.samples.append(
                    (feature_idx, encoded_caption)
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        feature_idx, encoded_caption = self.samples[idx]

        # Retrieve image feature
        image_feature = self.features[feature_idx]

        # Convert caption to tensor
        encoded_caption = torch.tensor(
            encoded_caption,
            dtype=torch.long
        )

        # Prepare input and target sequences
        caption_input = encoded_caption[:-1]
        caption_target = encoded_caption[1:]

        return image_feature, caption_input, caption_target
