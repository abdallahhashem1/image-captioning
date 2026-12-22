
import torch
from configuration.config_loader import load_config, get_project_path
from models.decoder import ImageCaptioningDecoder


def load_caption_model(device):
    config = load_config("config_flickr30k.yaml")

    checkpoint_path = get_project_path(
        config["checkpoint"]["path"]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model_config = checkpoint["model_config"]
    word_to_idx = checkpoint["word_to_idx"]
    idx_to_word = checkpoint["idx_to_word"]

    model = ImageCaptioningDecoder(
        vocab_size=len(word_to_idx),
        feature_dim=config["image"]["feature_dim"],
        embedding_dim=model_config["embedding_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, word_to_idx, idx_to_word, checkpoint["max_caption_length"]


def generate_caption(
    model,
    image_feature,
    word_to_idx,
    idx_to_word,
    max_length,
    device
):
    model.eval()

    start_token = word_to_idx["<start>"]
    end_token = word_to_idx["<end>"]

    generated_tokens = [start_token]

    image_feature = image_feature.unsqueeze(0).to(device)

    with torch.no_grad():
        hidden_state = model.init_hidden_state(image_feature)

        for _ in range(max_length - 1):
            current_token = torch.tensor(
                [[generated_tokens[-1]]],
                dtype=torch.long,
                device=device
            )

            embedding = model.embedding(current_token)

            lstm_output, hidden_state = model.lstm(
                embedding,
                hidden_state
            )

            output = model.fc(
                model.dropout(lstm_output)
            )

            predicted_token = output[:, -1, :].argmax(dim=-1).item()

            if predicted_token == end_token:
                break

            generated_tokens.append(predicted_token)

    words = [
        idx_to_word[token]
        for token in generated_tokens[1:]
        if token in idx_to_word
    ]

    return " ".join(words)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, word_to_idx, idx_to_word, max_length = load_caption_model(device)

    print("Model loaded successfully!")
    print("Device:", device)
    print("Vocabulary size:", len(word_to_idx))
    print("Maximum caption length:", max_length)
