import torch
from configuration.config_loader import load_config, get_project_path

config = load_config("config_flickr30k.yaml")

features_path = get_project_path(
    config["dataset"]["features_path"]
)

data = torch.load(
    features_path,
    map_location="cpu",
    weights_only=False
)

print("Data type:", type(data))

if isinstance(data, dict):
    print("\nKeys:")
    for key, value in data.items():
        print(f"{key}: {type(value)}")

        if isinstance(value, torch.Tensor):
            print("Shape:", value.shape)
        elif isinstance(value, list):
            print("Length:", len(value))

elif isinstance(data, torch.Tensor):
    print("Shape:", data.shape)