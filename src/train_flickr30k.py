
import json
import torch
import torch.nn as nn

from configuration.config_loader import load_config, get_project_path
from src.flickr30k_dataloader import create_dataloaders
from models.decoder import ImageCaptioningDecoder


def prepare_batch(image_features, captions, device):

    image_features = image_features.to(device)
    captions = captions.to(device)

    # Teacher Forcing
    captions_input = captions[:, :-1]
    captions_target = captions[:, 1:]

    return image_features, captions_input, captions_target


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    pad_idx,
    grad_clip
):

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for image_features, captions in loader:

        image_features, captions_input, captions_target = (
            prepare_batch(image_features, captions, device)
        )

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        outputs = model(image_features, captions_input)

        # Calculate loss
        loss = criterion(
            outputs.reshape(-1, outputs.size(-1)),
            captions_target.reshape(-1)
        )

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip
        )

        optimizer.step()

        # Accumulate non-padding token loss
        valid_tokens = captions_target.ne(pad_idx).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid tokens found in training dataset.")

    return total_loss / total_tokens


def evaluate_one_epoch(
    model,
    loader,
    criterion,
    device,
    pad_idx,
    max_batches=None
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for batch_idx, (image_features, captions) in enumerate(loader):

            if max_batches is not None and batch_idx >= max_batches:
                break

            image_features, captions_input, captions_target = (
                prepare_batch(image_features, captions, device)
            )

            outputs = model(image_features, captions_input)

            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)),
                captions_target.reshape(-1)
            )

            valid_tokens = captions_target.ne(pad_idx).sum().item()

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid tokens found in evaluation dataset.")

    return total_loss / total_tokens


def build_optimizer(model, learning_rate, weight_decay):

    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():

        if not param.requires_grad:
            continue

        if (
            param.ndim < 2
            or "norm" in name.lower()
            or name.endswith(".bias")
        ):
            no_decay_params.append(param)

        else:
            decay_params.append(param)

    param_groups = [
        {
            "params": decay_params,
            "weight_decay": weight_decay
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0
        }
    ]

    return torch.optim.AdamW(
        param_groups,
        lr=learning_rate
    )


def save_checkpoint(
    model,
    optimizer,
    processor,
    epoch,
    train_loss,
    train_eval_nll,
    val_nll,
    best_val_nll,
    config
):

    checkpoint_config = config["checkpoint"]

    checkpoint_path = get_project_path(
        checkpoint_config["path"]
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "train_eval_nll": train_eval_nll,
        "val_nll": val_nll,
        "best_val_nll": best_val_nll,

        # Save model configuration
        "model_config": config["model"],

        # Save vocabulary for inference
        "word_to_idx": processor.word_to_idx,
        "idx_to_word": processor.idx_to_word,
        "max_caption_length": processor.max_caption_length
    }

    if not checkpoint_config.get("save_optimizer", True):
        checkpoint.pop("optimizer_state_dict")

    torch.save(checkpoint, checkpoint_path)

    print("Best checkpoint saved:", checkpoint_path)

    return checkpoint_path


def save_training_history(history):

    history_path = get_project_path(
        "checkpoints/flickr30k_training_history.json"
    )

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("Training history saved:", history_path)


def train_model(
    model,
    train_loader,
    val_loader,
    processor,
    config
):

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    # Vocabulary configuration
    vocab_size = processor.get_vocabulary_size()
    pad_idx = processor.word_to_idx["<pad>"]

    # Training configuration
    train_cfg = config["training"]
    scheduler_cfg = config["scheduler"]

    epochs = train_cfg["epochs"]
    learning_rate = train_cfg["learning_rate"]
    weight_decay = train_cfg.get("weight_decay", 0.01)
    label_smoothing = train_cfg.get("label_smoothing", 0.1)
    grad_clip = train_cfg.get("grad_clip", 5.0)

    early_stopping_patience = train_cfg.get(
        "early_stopping_patience", 5
    )

    # Training loss
    train_criterion = nn.CrossEntropyLoss(
        ignore_index=pad_idx,
        label_smoothing=label_smoothing
    )

    # Evaluation loss without label smoothing
    eval_criterion = nn.CrossEntropyLoss(
        ignore_index=pad_idx
    )

    # Optimizer
    optimizer = build_optimizer(
        model,
        learning_rate,
        weight_decay
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=scheduler_cfg["factor"],
        patience=scheduler_cfg["patience"],
        min_lr=scheduler_cfg["min_lr"]
    )

    # Early stopping variables
    best_val_nll = float("inf")
    best_checkpoint_path = None
    epochs_without_improvement = 0

    history = []

    # Model information
    trainable_params = sum(
        param.numel()
        for param in model.parameters()
        if param.requires_grad
    )

    print("\n========== Flickr30k Training ==========")

    print("Device:", device)
    print("Vocabulary size:", vocab_size)
    print("Trainable parameters:", f"{trainable_params:,}")
    print("Maximum epochs:", epochs)
    print("Learning rate:", learning_rate)
    print("Weight decay:", weight_decay)
    print("Label smoothing:", label_smoothing)
    print("Gradient clipping:", grad_clip)
    print("Early stopping patience:", early_stopping_patience)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    # Training loop
    for epoch in range(epochs):

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch [{epoch + 1}/{epochs}] "
            f"(LR: {current_lr:.6f})"
        )

        # Training
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=train_criterion,
            optimizer=optimizer,
            device=device,
            pad_idx=pad_idx,
            grad_clip=grad_clip
        )

        # Evaluate training performance on a sample
        train_eval_nll = evaluate_one_epoch(
            model=model,
            loader=train_loader,
            criterion=eval_criterion,
            device=device,
            pad_idx=pad_idx,
            max_batches=32
        )

        # Full validation evaluation
        val_nll = evaluate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=eval_criterion,
            device=device,
            pad_idx=pad_idx
        )

        generalization_gap = val_nll - train_eval_nll

        print(f"Train Loss (smoothed): {train_loss:.4f}")
        print(f"Train NLL: {train_eval_nll:.4f}")
        print(f"Validation NLL: {val_nll:.4f}")
        print(f"Generalization Gap: {generalization_gap:+.4f}")

        # Save epoch history
        history.append({
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train_loss": round(train_loss, 5),
            "train_eval_nll": round(train_eval_nll, 5),
            "val_nll": round(val_nll, 5),
            "generalization_gap": round(generalization_gap, 5)
        })

        save_training_history(history)

        # Update scheduler
        scheduler.step(val_nll)

        # Check validation improvement
        if val_nll < best_val_nll - 1e-4:

            best_val_nll = val_nll
            epochs_without_improvement = 0

            best_checkpoint_path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                processor=processor,
                epoch=epoch + 1,
                train_loss=train_loss,
                train_eval_nll=train_eval_nll,
                val_nll=val_nll,
                best_val_nll=best_val_nll,
                config=config
            )

            print("New best model!")

        else:

            epochs_without_improvement += 1

            print(
                f"No validation improvement: "
                f"{epochs_without_improvement}/"
                f"{early_stopping_patience}"
            )

            if epochs_without_improvement >= early_stopping_patience:

                print(
                    f"\nEarly stopping at epoch {epoch + 1}"
                )

                break

    # Restore best model
    if best_checkpoint_path is None:

        raise RuntimeError(
            "Training finished without saving a checkpoint."
        )

    best_checkpoint = torch.load(
        best_checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    print("\n========== Training Completed ==========")

    print("Best epoch:", best_checkpoint["epoch"])
    print("Best validation NLL:", best_checkpoint["best_val_nll"])
    print("Best checkpoint:", best_checkpoint_path)

    return model


def main():

    # Load Flickr30k configuration
    config = load_config("config_flickr30k.yaml")

    # Create DataLoaders and vocabulary
    train_loader, val_loader, test_loader, processor = (
        create_dataloaders()
    )

    # Build model
    model = ImageCaptioningDecoder(
        vocab_size=processor.get_vocabulary_size(),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"]
    )

    # Start training
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        processor=processor,
        config=config
    )


if __name__ == "__main__":
    main()
