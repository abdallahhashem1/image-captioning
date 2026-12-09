
import torch
import torch.nn as nn

from configuration.config_loader import load_config, get_project_path
from src.data_splitting import prepare_data
from src.trainer import validate_one_epoch
from models.decoder import ImageCaptioningDecoder


def main():

    # Load configuration
    config = load_config()

    # Prepare datasets
    _, _, test_loader, vocab, max_caption_length = prepare_data()

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Initialize model
    model = ImageCaptioningDecoder(
        vocab_size=len(vocab),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"]
    )

    # Load best checkpoint
    checkpoint_path = get_project_path(
        "checkpoints/best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    print("\nBest Checkpoint Loaded Successfully!")
    print("Best Epoch:", checkpoint["epoch"])
    print("Validation Loss:", checkpoint["val_loss"])

    # Evaluate on test set
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.word2idx["<pad>"]
    )

    test_loss = validate_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        vocab_size=len(vocab),
        pad_idx=vocab.word2idx["<pad>"]
    )

    print("\nTest Evaluation Results:")
    print(f"Test Loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()
