
from io import BytesIO
from pathlib import Path
import random
from PIL import Image
import numpy as np
import requests
from typing import List, Tuple
# To install, use: pip install git+https://github.com/StavHi/imgaug
from imgaug import augmenters as iaa

from card_class import CardImage
# Function to fetch and download a random background from Lorem Picsum


def download_random_background() -> Image.Image:
    use_downloaded_imgs = np.random.choice([True, False], p=[0.7, 0.3])
    img = None
    if use_downloaded_imgs:
        img = random.choice(list(Path("backgrounds").rglob("*.*")))
        img = Image.open(img).convert("RGBA")
    else:
        # Lorem Picsum provides random images. You can specify image size if
        # needed.
        # For example, a random image with a 1920x1080 resolution:
        image_url = "https://picsum.photos/1920/1080"

        # Send a GET request to download the image
        response = requests.get(image_url)

        if response.status_code == 200:
            # Open and display the image using PIL
            img = Image.open(BytesIO(response.content))
        else:
            print("Failed to fetch image.")
    return img


def get_augmentation_pipeline():
    """
    Augmentations for the whole image to better predict the images
    (making the images look less digital)
    """
    # Taken from https://github.com/hj3yoo/mtg_card_detector
    # Adds lightining and shadowing to the image for better detection
    seq = []
    aug_funcs = [
        iaa.Multiply((0.5, 1.2)),  # darken / brighten the whole image
        iaa.BlendAlphaSimplexNoise(foreground=iaa.Add(64),
                                   per_channel=0.1,
                                   # Larger noise for a shadow effect
                                   size_px_max=[50, 60],
                                   upscale_method="cubic"),
        iaa.AdditiveGaussianNoise(scale=random.uniform(0, 0.05) * 255,
                                  per_channel=0.1),  # Noises
        iaa.Dropout(p=[0, 0.05], per_channel=0.1)
        ]
    for aug_func in aug_funcs:
        if random.choice([True, False]):
            seq.append(aug_func)
    return iaa.Sequential(seq)


class ImageGenerator:
    """
    Generates k (random number) cards and a background image.
    Also, merges them together and aguments the whole image.
    """
    def __init__(self):
        self.num_of_cards: int = random.randint(1, 10)
        self.background: Image.Image = download_random_background()
        self.list_of_cards_paths: List[Path] = random.choices(
            list(Path("card_images").glob("*")), k=self.num_of_cards)
        self.list_of_cards: List[Tuple[Image.Image, str]] = []

    # Define the transformation pipeline using torchvision
    def generate(self) -> Tuple[Image.Image, str]:
        """
        Returns the image with the background and the cards,
        also a string with all the labels of the cards in YOLO format.
        """
        self.list_of_cards = [CardImage(card).run() for card in
                              self.list_of_cards_paths]
        image = self.background
        for card, _ in self.list_of_cards:
            image.paste(card, (0, 0), card)
        lables = '\n'.join([card[1] for card in self.list_of_cards])
        agumentation_pipeline = get_augmentation_pipeline()
        image = agumentation_pipeline.augment_image(
            np.array(image))
        image = Image.fromarray(image)
        return image, lables


if __name__ == "__main__":
    a = ImageGenerator().generate()
    a[0].show()
    print(a[1])
