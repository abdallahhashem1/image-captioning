
import torch
import torch.nn as nn

from configuration.config_loader import load_config
from src.flickr30k_dataloader import create_dataloaders
from models.decoder import ImageCaptioningDecoder


def test_training_step():

    # Load configuration
    config = load_config("config_flickr30k.yaml")

    # Create DataLoader and vocabulary
    train_loader, _, _, processor = create_dataloaders()

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Build model
    model = ImageCaptioningDecoder(
        vocab_size=processor.get_vocabulary_size(),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"]
    ).to(device)

    model.train()

    # Get one batch and use only 2 samples for the test
    image_features, captions = next(iter(train_loader))

    image_features = image_features[:2].to(device)
    captions = captions[:2].to(device)

    # Teacher Forcing
    captions_input = captions[:, :-1]
    captions_target = captions[:, 1:]

    print("\n--- Input Shapes ---")
    print("Image features:", image_features.shape)
    print("Captions input:", captions_input.shape)
    print("Captions target:", captions_target.shape)

    # Loss function
    pad_idx = processor.word_to_idx["<pad>"]

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_idx,
        label_smoothing=config["training"]["label_smoothing"]
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )

    # Reset gradients
    optimizer.zero_grad(set_to_none=True)

    # Forward pass
    outputs = model(image_features, captions_input)

    print("\n--- Forward Pass ---")
    print("Output shape:", outputs.shape)

    # Calculate loss
    loss = criterion(
        outputs.reshape(-1, outputs.size(-1)),
        captions_target.reshape(-1)
    )

    print("Loss:", loss.item())

    # Backward pass
    loss.backward()

    print("\n--- Gradient Check ---")

    gradients_exist = False

    for name, param in model.named_parameters():

        if param.requires_grad:

            if param.grad is None:
                raise RuntimeError(f"Missing gradient: {name}")

            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Invalid gradient: {name}")

            if param.grad.abs().sum().item() > 0:
                gradients_exist = True

    assert gradients_exist, "No effective gradients found."

    print("All gradients are finite and valid.")

    # Gradient clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=config["training"]["grad_clip"]
    )

    print("Gradient norm:", grad_norm.item())

    # Optimizer step
    optimizer.step()

    print("\nOptimizer step completed.")

    print("\nFlickr30k Training Step Test Passed!")


if __name__ == "__main__":
    test_training_step()
