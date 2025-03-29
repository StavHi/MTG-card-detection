from pathlib import Path
import logging
from tqdm import tqdm
from image_generation import ImageGenerator
import config

YAML_FILE = f"""
path: {config.DATASET_PATH} # dataset root dir
train: train/images # train images (relative to 'path') 4 images
val: val/images # val images (relative to 'path') 4 images
test: test/images # test images (optional)

# Classes
names:
  0: card
"""
TRAIN_PATH = Path("datasets/train")
VAL_PATH = Path("datasets/val")
TEST_PATH = Path("datasets/test")

logger = logging.getLogger("DATASET_CREATION")


def create_YAML_file():
    Path("dataset.yaml").write_text(YAML_FILE)


def create_images(path: Path, num_of_images: int):
    for idx in tqdm(range(num_of_images)):
        try:
            image, labels = ImageGenerator().generate()
            image.convert("RGB").save(path/"images"/f"image_{idx}.png")
            (path/"labels"/f"image_{idx}.txt").write_text(labels)
        except Exception:
            logger.info("Couldn't generate image")


def create_dataset(num_train_images: int = 20000, num_val_images: int = 4000,
                   num_test_images: int = 4000):
    """
    Creates dataset in YOLO format.
    """
    create_YAML_file()
    for curr_path, num_images in [(TRAIN_PATH, num_train_images),
                                  (VAL_PATH, num_val_images),
                                  (TEST_PATH, num_test_images)]:
        for sub_dir in ["images", "labels"]:
            if not (curr_path/sub_dir).exists():
                (curr_path/sub_dir).mkdir(parents=True)
        create_images(curr_path, num_images)


if __name__ == "__main__":
    create_dataset()
