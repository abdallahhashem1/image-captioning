
from configuration.config_loader import load_config
from src.data_splitting import prepare_data
from models.attention_decoder import AttentionCaptioningDecoder
from src.trainer import train_model


def main():
    # Load configuration
    config = load_config()

    # Prepare datasets and data loaders
    (
        train_loader,
        val_loader,
        test_loader,
        vocab,
        max_caption_length
    ) = prepare_data()

    print("\nData Preparation Completed!")
    print("Vocabulary Size:", len(vocab))
    print("Maximum Caption Length:", max_caption_length)

    # Initialize Attention Captioning Model
    model = AttentionCaptioningDecoder(
        vocab_size=len(vocab),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        attention_dim=256,
        dropout=config["model"]["dropout"]
    )



    print("\nAttention Model Initialized Successfully!")
    print(model)

    # Train the model
    trained_model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocab=vocab,
        config=config
    )

    print("\nAttention Model Training Completed!")


if __name__ == "__main__":
    main()
