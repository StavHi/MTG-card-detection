
from io import BytesIO
from pathlib import Path
import random
from PIL import Image
import numpy as np
import requests
from typing import List, Tuple

from card_class import CardImage
# Function to fetch and download a random background from Lorem Picsum


def download_random_background() -> Image:
    use_downloaded_imgs = np.random.choice([True, False], p=[0.7, 0.3])
    img = None
    if use_downloaded_imgs:
        img = random.choice(list(Path("backgrounds").rglob("*.*")))
        img = Image.open(img).convert("RGBA")
    
    else:
        # Lorem Picsum provides random images. You can specify image size if needed.
        # For example, a random image with a 1920x1080 resolution:
        image_url = "https://picsum.photos/1920/1080"  # Random image of 1920x1080 resolution

        # Send a GET request to download the image
        response = requests.get(image_url)

        if response.status_code == 200:
            # Open and display the image using PIL
            img = Image.open(BytesIO(response.content))
        else:
            print("Failed to fetch image.")
    return img


class ImageGenerator:
    def __init__(self):
        self.num_of_cards: int = random.randint(1, 10)
        self.background: Image = download_random_background()
        self.list_of_cards_paths: List[Path] = random.choices(list(Path("card_images").glob("*")), k=self.num_of_cards)
        self.list_of_cards: List[Tuple[Image, str]] = []

    def generate(self) -> Tuple[Image, str]:
        self.list_of_cards = [CardImage(card).run() for card in self.list_of_cards_paths]
        for card, _ in self.list_of_cards:
            self.background.paste(card, (0, 0), card)
        lables = '\n'.join([card[1] for card in self.list_of_cards])
        return self.background, lables

if __name__ == "__main__":
    a = ImageGenerator().generate()
    a[0].show()
    print(a[1])