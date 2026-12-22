
from torch.utils.data import DataLoader

from src.flickr30k_dataset import Flickr30kDataset
from src.image_preprocessing import transform

from configuration.config_loader import get_project_path


DATA_DIR = get_project_path("Data/Data_30K")

IMAGE_DIR = DATA_DIR / "flickr30k-images"
ANNOTATIONS_FILE = DATA_DIR / "train.json"


def main():

    dataset = Flickr30kDataset(
        annotations_file=ANNOTATIONS_FILE,
        images_dir=IMAGE_DIR,
        transform=transform
    )

    print("Dataset size:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    images, captions = next(iter(loader))

    print("Number of images:", images.size(0))
    print("Number of captions:", len(captions))
    print("Captions per image:", len(captions[0]))

    print("\nFirst image captions:")

    for caption_group in captions:
        print("-", caption_group[0])


if __name__ == "__main__":
    main()
