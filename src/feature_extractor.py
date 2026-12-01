
import torch
import torch.nn as nn
from torchvision import models


class ResNetFeatureExtractor:

    def __init__(self):

        weights = models.ResNet50_Weights.DEFAULT

        self.model = models.resnet50(weights=weights)

        # Remove classification head
        self.model.fc = nn.Identity()

        # Freeze parameters
        for param in self.model.parameters():
            param.requires_grad = False

        # Evaluation mode
        self.model.eval()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = self.model.to(self.device)

    def extract_features(self, images):

        images = images.to(self.device)

        with torch.no_grad():
            features = self.model(images)

        return features
