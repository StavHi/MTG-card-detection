from io import BytesIO
import json
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple
import cv2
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
import itertools

WEIGHTS_PATH = "mtg_cards_detect_weights.pt"
API_SCRYFALL = "https://api.scryfall.com/cards"


class FrameData(NamedTuple):
    mask_index: int
    mask: Polygon
    frame: 'Result'
    sharpness_score: float


class ImagePrediction(BaseModel):
    mtg_card_name: str
    probability: float


class ImageMatch(BaseModel):
    idx: int
    probability: float


class MaskData(NamedTuple):
    xy: torch.tensor


class PredictionData(NamedTuple):
    masks: MaskData
    orig_img: torch.tensor


# Function to calculate image sharpness using the variance of the Laplacian
def calculate_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var


def predict_video(video_path: Path) -> Image:
    model = YOLO(WEIGHTS_PATH)
    video_prediction = model.track(video_path, show=True)
    card_ids = set(itertools.chain.from_iterable([result.boxes.id.numpy().astype(int) for result in video_prediction]))
    sharpness_scores = [calculate_sharpness(x.orig_img) for x in video_prediction]
    sharpness_scores = np.array(sharpness_scores) / max(sharpness_scores)
    card_id_to_frame_data = {card_id: [FrameData(i, Polygon(result.masks.xy[i]).buffer(-20).buffer(20), result,
                                                 sharpness_score)
                                             for sharpness_score, result in zip(sharpness_scores, video_prediction)
                                             for i, curr_id in enumerate(result.boxes.id.numpy())
                                             if curr_id == card_id] for card_id in card_ids}
    card_id_to_sorted_areas = {card_id:
                            [x.mask.area for x in sorted(mask_and_frame, key=lambda mask_and_frame:
                                mask_and_frame.mask.area)[::-1]] for card_id,
                            mask_and_frame in card_id_to_frame_data.items()}
    card_id_to_sorted_areas_filtered = {card_id:
                            [x for x in mask_and_frame if x.mask.area > 0.9 * card_id_to_sorted_areas[card_id][0]] for card_id,
                            mask_and_frame in card_id_to_frame_data.items()}
        # Filter blurry frames
    card_id_to_best_frame_data = {k: max(v, key=lambda y: y.sharpness_score)
                                      for k, v in card_id_to_sorted_areas_filtered.items() if len(v) > 0}


    for card_id, frame_data in card_id_to_best_frame_data.items():
        prediction_data = PredictionData(MaskData([frame_data.frame.masks.xy[frame_data.mask_index]]),
                                          cv2.cvtColor(frame_data.frame.orig_img, cv2.COLOR_BGR2RGB))
        get_cards(prediction_data)

def get_card_from_all_options(client: genai.Client, scryfall_cards: Dict,
                              list_of_cards: List[Image.Image]):
    if len(scryfall_cards["data"]) > 1:
        print("Chosen more the one card, trying to filter based on gemini.")
        scryfall_images = [
            Image.open(BytesIO(requests.get(card["image_uris"]
                                            ["normal"]).content))
            for card in scryfall_cards["data"] if "image_uris" in card]
        scryfall_cards = [card for card in scryfall_cards["data"] if
                          "image_uris" in card]
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                *list_of_cards,
                "These are the same card with diferent orientation, \n"
                "What is the best match in the following pictures?, "
                "provide me an idx related to the list I sent you",
                *scryfall_images],
            config={
                "response_mime_type": "application/json",
                "response_schema": ImageMatch
            })
        card_best_match_gemini = json.loads(response.text)
        chosen_idx = card_best_match_gemini["idx"]
    else:
        chosen_idx = 0
        scryfall_cards = scryfall_cards["data"]
    return scryfall_cards[chosen_idx]


def find_card_details(list_of_cards: List[Image.Image]) -> str:
    path = Path("api_keys.json")
    key = json.loads(path.read_text()).get("GOOGLE_API")
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=["These are the same card with diferent orientation, "
                  "what is the MTG card name", *list_of_cards],
        config={
            "response_mime_type": "application/json",
            "response_schema": ImagePrediction
        }
    )
    card_details_gemini = json.loads(response.text)
    print(card_details_gemini)
    card_name = card_details_gemini['mtg_card_name'].replace(
        ",", " ").replace("-", " ")
    api_link = f"{API_SCRYFALL}/search?q={card_name}&unique=prints"
    scryfall_cards = requests.get(api_link)
    scryfall_cards = json.loads(scryfall_cards.text)
    scryfall_card = get_card_from_all_options(client, scryfall_cards,
                                              list_of_cards)
    return scryfall_card


def get_all_card_images(clean_poly: Polygon, prediction) -> Tuple[List, torch.Tensor]:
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
                                          dtype=torch.float32))
        # Convert back to uint8 (0-255) if needed
        final_card = final_card.clamp(0, 255).byte()
        bound_points = np.array(normalized_frame.exterior.bounds).astype(
            int)
        card_crop_data = [bound_points[1], bound_points[0], bound_points[3] -
                            bound_points[1], bound_points[2] - bound_points[0]]
        cropped_card = TF.crop(final_card, *card_crop_data)
        all_cards_rotated.append(cropped_card)
    return all_cards_rotated, final_card


def get_cards(prediction: Results):
    for coordinate in prediction.masks.xy:
        poly = Polygon(coordinate)
        clean_poly = poly.buffer(-20).buffer(20)
        all_cards_rotated, final_card = get_all_card_images(clean_poly, prediction)
        for x in all_cards_rotated:
            plt.imshow(x.permute(1, 2, 0)); plt.show()
        all_cards_pil = [TF.to_pil_image(card) for card in all_cards_rotated]
        scryfall_card_data = find_card_details(all_cards_pil)
        print(scryfall_card_data["scryfall_uri"])
    return final_card


if __name__ == "__main__":
    predict_video(Path("test3.mp4"))
