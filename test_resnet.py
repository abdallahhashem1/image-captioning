
import torch
from PIL import Image
from torchvision import models

from configuration.config_loader import get_project_path
from src.image_preprocessing import transform


def test_resnet(image_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load pretrained ResNet50
    weights = models.ResNet50_Weights.DEFAULT

    model = models.resnet50(weights=weights)
    model = model.to(device)
    model.eval()

    # Load image using project preprocessing
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Run classification
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    # Get top 10 predictions
    top_probabilities, top_indices = probabilities.topk(10, dim=1)

    categories = weights.meta["categories"]

    print("\nTop 10 ImageNet Predictions:\n")

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        label = categories[index.item()]

        print(f"{label}: {probability.item() * 100:.2f}%")


if __name__ == "__main__":

    image_path = get_project_path(
        "Data/images_to_test/girl.jpg"
    )

    test_resnet(image_path)
