
import torch
import torch.nn as nn

from configuration.config_loader import get_project_path


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    vocab_size,
    pad_idx
):
    model.train()

    total_loss = 0.0
    total_tokens = 0

    for image_features, captions_input, captions_target in loader:

        image_features = image_features.to(device)
        captions_input = captions_input.to(device)
        captions_target = captions_target.to(device)

        # Reset gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        outputs = model(image_features, captions_input)

        # Reshape outputs and targets
        outputs = outputs.reshape(-1, vocab_size)
        targets = captions_target.reshape(-1)

        # Calculate loss
        loss = criterion(outputs, targets)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        # Update parameters
        optimizer.step()

        # Count non-padding tokens
        valid_tokens = captions_target.ne(pad_idx).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid tokens found in training dataset.")

    average_loss = total_loss / total_tokens

    return average_loss


def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
    vocab_size,
    pad_idx
):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for image_features, captions_input, captions_target in loader:

            image_features = image_features.to(device)
            captions_input = captions_input.to(device)
            captions_target = captions_target.to(device)

            # Forward pass
            outputs = model(image_features, captions_input)

            # Reshape outputs and targets
            outputs = outputs.reshape(-1, vocab_size)
            targets = captions_target.reshape(-1)

            # Calculate loss
            loss = criterion(outputs, targets)

            # Count non-padding tokens
            valid_tokens = captions_target.ne(pad_idx).sum().item()

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid tokens found in validation dataset.")

    average_loss = total_loss / total_tokens

    return average_loss


def save_checkpoint(
    model,
    optimizer,
    epoch,
    train_loss,
    val_loss,
    best_val_loss
):
    checkpoint_dir = get_project_path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "attention_best_model.pth"

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss
    }

    torch.save(checkpoint, checkpoint_path)

    print("Best model saved:", checkpoint_path)


def train_model(
    model,
    train_loader,
    val_loader,
    vocab,
    config
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    vocab_size = len(vocab)
    pad_idx = vocab.word2idx["<pad>"]

    epochs = config["training"]["epochs"]
    learning_rate = config["training"]["learning_rate"]

    # Loss function
    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_idx
    )

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")

    print(f"Training on: {device}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Number of epochs: {epochs}")

    for epoch in range(epochs):

        print(f"\nEpoch [{epoch + 1}/{epochs}]")

        # Training
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            vocab_size=vocab_size,
            pad_idx=pad_idx
        )

        # Validation
        val_loss = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            vocab_size=vocab_size,
            pad_idx=pad_idx
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                train_loss=train_loss,
                val_loss=val_loss,
                best_val_loss=best_val_loss
            )

            print("New best model!")

    print("\nTraining Finished!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")

    return model
