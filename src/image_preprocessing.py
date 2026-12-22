
from torchvision import transforms
from configuration.config_loader import load_config


def get_image_transform(config_name="config.yaml"):
    config = load_config(config_name)

    image_size = config["image"]["size"]
    mean = config["image"]["mean"]
    std = config["image"]["std"]

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    return transform


# Default transform for Flickr8k
transform = get_image_transform()
