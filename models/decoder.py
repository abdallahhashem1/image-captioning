

import torch.nn as nn


class ImageCaptioningDecoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        feature_dim=2048,
        embedding_dim=256,
        hidden_dim=512,
        num_layers=1,
        dropout=0.5
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Word Embedding
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

        # Initialize Hidden State from Image Features
        self.init_hidden = nn.Linear(
            feature_dim,
            num_layers * hidden_dim
        )

        # Initialize Cell State from Image Features
        self.init_cell = nn.Linear(
            feature_dim,
            num_layers * hidden_dim
        )

        # LSTM Decoder
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Output Layer
        self.fc = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def init_hidden_state(self, image_features):

        batch_size = image_features.size(0)

        h0 = self.init_hidden(image_features)
        c0 = self.init_cell(image_features)

        h0 = h0.view(
            batch_size,
            self.num_layers,
            self.hidden_dim
        )

        c0 = c0.view(
            batch_size,
            self.num_layers,
            self.hidden_dim
        )

        h0 = h0.permute(1, 0, 2)
        c0 = c0.permute(1, 0, 2)

        return h0, c0

    def forward(self, image_features, captions):

        # Convert caption token IDs into embeddings
        embeddings = self.embedding(captions)

        # Initialize LSTM hidden and cell states
        h0, c0 = self.init_hidden_state(image_features)

        # Process word embeddings using LSTM
        lstm_output, (hidden, cell) = self.lstm(
            embeddings,
            (h0, c0)
        )

        # Apply dropout
        lstm_output = self.dropout(lstm_output)

        # Predict vocabulary scores
        outputs = self.fc(lstm_output)

        return outputs


def build_decoder_from_config(config, vocab):

    model_config = config["model"]
    image_config = config["image"]

    model = ImageCaptioningDecoder(
        vocab_size=len(vocab),
        feature_dim=image_config["feature_dim"],
        embedding_dim=model_config["embedding_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"]
    )

    return model
