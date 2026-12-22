
import yaml
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_name="config.yaml"):
    config_path = PROJECT_ROOT / "configuration" / config_name

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def get_project_path(relative_path):
    return PROJECT_ROOT / relative_path
