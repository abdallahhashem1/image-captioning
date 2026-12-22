
import json
from pathlib import Path


DATA_DIR = Path("Data/Data_30K")
IMAGE_DIR = DATA_DIR / "flickr30k-images"

SPLITS = {
    "Train": DATA_DIR / "train.json",
    "Validation": DATA_DIR / "val.json",
    "Test": DATA_DIR / "test.json"
}


def load_split(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    records = list(data.values())

    filenames = [item["filename"] for item in records]

    total_captions = sum(
        len(item["captions"]) for item in records
    )

    return records, filenames, total_captions


def main():

    split_filenames = {}

    print("Flickr30k Dataset Inspection\n")

    for split_name, json_path in SPLITS.items():

        records, filenames, total_captions = load_split(json_path)

        split_filenames[split_name] = set(filenames)

        missing_images = [
            filename
            for filename in filenames
            if not (IMAGE_DIR / filename).exists()
        ]

        caption_counts = [
            len(item["captions"]) for item in records
        ]

        print(f"{split_name}:")
        print("Images:", len(records))
        print("Captions:", total_captions)
        print("Unique filenames:", len(set(filenames)))
        print("Missing images:", len(missing_images))
        print("Min captions per image:", min(caption_counts))
        print("Max captions per image:", max(caption_counts))
        print("-" * 40)

    # Check overlap between splits
    train = split_filenames["Train"]
    val = split_filenames["Validation"]
    test = split_filenames["Test"]

    print("\nSplit Overlap Check:")
    print("Train & Validation:", len(train & val))
    print("Train & Test:", len(train & test))
    print("Validation & Test:", len(val & test))

    print("\nTotal unique images:", len(train | val | test))


if __name__ == "__main__":
    main()
