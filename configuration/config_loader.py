
import yaml
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config():
    config_path = PROJECT_ROOT / "configuration" / "config.yaml"

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config


def get_project_path(relative_path):
    return PROJECT_ROOT / relative_path
