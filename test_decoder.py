
import torch

from models.decoder import ImageCaptioningDecoder


# Model configuration
vocab_size = 2486
feature_dim = 2048
embedding_dim = 256
hidden_dim = 512

batch_size = 16
caption_length = 37


# Create model
model = ImageCaptioningDecoder(
    vocab_size=vocab_size,
    feature_dim=feature_dim,
    embedding_dim=embedding_dim,
    hidden_dim=hidden_dim
)


# Create dummy image features
image_features = torch.randn(
    batch_size,
    feature_dim
)


# Create dummy captions
captions = torch.randint(
    low=0,
    high=vocab_size,
    size=(batch_size, caption_length)
)


# Forward pass
outputs = model(image_features, captions)


# Print tensor shapes
print("Image Features:", image_features.shape)
print("Captions:", captions.shape)
print("Output:", outputs.shape)
