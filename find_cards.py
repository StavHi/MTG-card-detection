import json
from pathlib import Path
from typing import List
import requests
from matplotlib import pyplot as plt
import numpy as np
from ultralytics import YOLO
from PIL import Image
from shapely import Polygon
from shapely.geometry import box
import torchvision.transforms.functional as TF
from ultralytics.engine.results import Results
import torch
from google import genai
from pydantic import BaseModel

WEIGHTS_PATH = "mtg_cards_detect_weights.pt"


class ImagePrediction(BaseModel):
    mtg_card_name: str
    probability: float
    link_scryfall: str


def predict(image_path: Path) -> Image:
    model = YOLO(WEIGHTS_PATH)
    prediction = model.predict(image_path)[0]
    get_cards(prediction)
    prediction_image = prediction.plot()
    prediction_pil = Image.fromarray(prediction_image)
    return prediction_pil


def find_card_details(list_of_cards: List[Image]) -> str:
    pass
    path = Path("api_keys.json")
    key = json.loads(path.read_text()).get("GOOGLE_API")
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=["These are the same card with diferent orientation, what is the MTG card name, also add the link to scryfall site for this card make sure the link is to the correct art", list_of_cards[0]],
        config={
            "response_mime_type": "application/json",
            "response_schema": ImagePrediction
        }
    )
    card_details_gemini = json.loads(response.text)
    api_link = "/".join(card_details_gemini["link_scryfall"].replace("https://", "https://api.").split("/")[:6]) + "?format=json"
    if "/cards/" not in api_link:
        api_link = api_link.replace("card", "cards")
    scrython_card = requests.get(api_link)
    scrython_card = json.loads(scrython_card.text)
    return scrython_card


def get_cards(prediction: Results):
    for coordinate in prediction.masks.xy:
        poly = Polygon(coordinate)
        clean_poly = poly.buffer(-20).buffer(20)
        frame = clean_poly.minimum_rotated_rectangle
        normalized_frame = box(*frame.bounds)
        card_coords = list(frame.exterior.coords)[:4]
        all_cards_rotated = []
        for i in range(4):
            final_card = TF.perspective(
                torch.tensor(prediction.orig_img, 
                             dtype=torch.float32).permute(2, 0, 1),
                torch.tensor(card_coords[i:] + card_coords[:i],
                             dtype=torch.float32),
                torch.tensor(np.array(
                    list(normalized_frame.exterior.coords)[:4]),
                    dtype=torch.float32)
            )
            # Convert back to uint8 (0-255) if needed
            final_card = final_card.clamp(0, 255).byte()
            bound_points = np.array(normalized_frame.exterior.bounds).astype(
                int)
            card_crop_data = [bound_points[1], bound_points[0], bound_points[3] -
                              bound_points[1], bound_points[2] - bound_points[0]]
            cropped_card = TF.crop(final_card, *card_crop_data)
            all_cards_rotated.append(cropped_card)
        # for x in all_cards_rotated:
        #     plt.imshow(x.permute(1, 2, 0)); plt.show()
        # break
        all_cards_pil = [TF.to_pil_image(card) for card in all_cards_rotated]
        card_details = find_card_details(all_cards_pil)
        print(card_details)
        print(scrython_card["scryfall_uri"])
    return final_card


if __name__ == "__main__":
    predict(Path("34.png"))
