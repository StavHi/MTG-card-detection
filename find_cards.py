from io import BytesIO
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple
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
from multiprocessing import Pool

import logging

from scryfall_query import query_db_by_card_name_and_idx, query_scryfall

WEIGHTS_PATH = "mtg_cards_detect_weights.pt"
DEBUG = False

logger = logging.getLogger("CARD FINDER")


class ImagePrediction(BaseModel):
    mtg_card_name: str
    probability: float


class ImageMatch(BaseModel):
    idx: int
    probability: float


def get_predicted_image(image_path: Path) -> Image.Image:
    """
    Uses YOLO to predict an image and return the image
    with YOLO's masks and bounding box.
    """
    model = YOLO(WEIGHTS_PATH)
    prediction = model.predict(image_path)[0]
    prediction_image = prediction.plot()
    prediction_pil = Image.fromarray(prediction_image)
    return prediction_pil


def predict(image_path: Path) -> Dict:
    """
    Uses YOLO to predict an image and return image's
    cards infomation.
    """
    logger.info("Loading YOLO model")
    model = YOLO(WEIGHTS_PATH)
    logger.info("Detecting cards in image")
    prediction = model.predict(image_path)[0]
    return get_cards(prediction)


def get_card_from_all_options(client: genai.Client,
                              scryfall_cards_img_urls: List[Tuple[id, str]],
                              list_of_cards: List[Image.Image]) -> int:
    """
    Given all options found by the Scryfall API or the DB.
    Queries using Gemini the best matched image and returns the best index in
    the DB.
    """
    logger.info("Querying Gemini to match the card with its possible"
                "candidates")
    if len(scryfall_cards_img_urls) > 1:
        logger.info("Chosen more the one card, trying to filter based on"
                    " gemini.")
        scryfall_images = [
            Image.open(BytesIO(requests.get(card_img_uri).content))
            for card_img_uri in scryfall_cards_img_urls]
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
    return chosen_idx


def find_card_details(list_of_cards: List[Image.Image]) -> Dict:
    """
    Given the 4 possible cards' rotations,
    finds the data about the image.
    """
    logger.info("Querying Gemini to find the card's name")
    key = os.environ['GEMINI_API_KEY']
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
    logger.info(f"Gemini respone: {card_details_gemini}")
    card_name = card_details_gemini['mtg_card_name'].replace(
        ",", " ").replace("-", " ")
    scryfall_cards_img_urls = query_scryfall(card_name)
    scryfall_card_idx = get_card_from_all_options(
        client, scryfall_cards_img_urls, list_of_cards)
    scryfall_card = query_db_by_card_name_and_idx(card_name,
                                                  scryfall_card_idx)
    return scryfall_card, card_name


def perspective_transform(prediction: Results, card_coords: List,
                          normalized_frame: Polygon,
                          first_idx_coord: int) -> torch.Tensor:
    """
    Does "reverse" perspective transform, by coverting the coordinates of the
    minimum rotated rectangle to coordinates that starts at (0, 0), parallel
    to x-axis (the image will look like the camera directly looks at it)
    """
    if len(card_coords) == 0:
        raise IndexError
    new_coords_order = card_coords[first_idx_coord:] + \
        card_coords[:first_idx_coord]
    img = torch.tensor(prediction.orig_img, dtype=torch.float32).permute(
            2, 0, 1).detach()
    startpoints = torch.tensor(new_coords_order, dtype=torch.float32)
    endpoints = torch.tensor(
        np.array(list(normalized_frame.exterior.coords)[:4]),
        dtype=torch.float32)
    return TF.perspective(img, startpoints, endpoints)


def get_all_card_images(clean_poly: Polygon,
                        prediction: Results) -> Tuple[List, torch.Tensor]:
    """
    Given the Polygon of the image (predicted by YOLO)
    And the prediction of the YOLO,
    returns the images that will look like the camera directly looks at it.
    (changing their perspective so they will be cropped better - with less
    background)
    """
    if clean_poly.is_empty:
        raise ValueError
    frame = clean_poly.minimum_rotated_rectangle
    normalized_frame = box(*frame.bounds)
    card_coords = list(frame.exterior.coords)[:4]
    all_cards_rotated = []
    for i in range(4):
        final_card = perspective_transform(prediction, card_coords,
                                           normalized_frame, i)
        # Convert back to uint8 (0-255) if needed
        final_card = final_card.clamp(0, 255).byte()
        bound_points = np.array(normalized_frame.exterior.bounds).astype(
            int)
        card_crop_data = [bound_points[1], bound_points[0], bound_points[3] -
                          bound_points[1], bound_points[2] - bound_points[0]]
        cropped_card = TF.crop(final_card, *card_crop_data)
        all_cards_rotated.append(cropped_card)
    return all_cards_rotated, final_card


def process_card(coordinate, prediction):
    """
    Process a single card (this will be run in a separate process).
    """
    poly = Polygon(coordinate)
    clean_poly = poly.buffer(-20).buffer(20)
    if clean_poly.area > 0 and not clean_poly.is_empty:
        all_cards_rotated, final_card = get_all_card_images(clean_poly,
                                                            prediction)
        if DEBUG:
            for x in all_cards_rotated:
                plt.imshow(x.permute(1, 2, 0))
                plt.show()
                break
        all_cards_pil = [TF.to_pil_image(card) for card in all_cards_rotated]
        scryfall_card_data, card_name = find_card_details(all_cards_pil)
        if scryfall_card_data is not None:
            logger.info(f"Card found: {card_name} - {
                scryfall_card_data['scryfall_uri']}")
            return (card_name, scryfall_card_data)
        else:
            logger.info(f"Didn't detect any cards for {card_name}")
    return None


def get_cards(prediction: Results) -> List[Dict]:
    """
    Given a YOLO prediction of a single image,
    first preprocess all the cards, and
    then query Gemini and Scryfall APIs to find the data
    of the best matching image.
    Returns information about the image.
    """
    logger.info("Getting cards' information after detection by YOLO model")
    cards_data = []
    coordinates = prediction.masks.xy

    # Initialize a multiprocessing Pool
    with Pool() as pool:
        results = []
        for idx, coordinate in enumerate(coordinates):
            result = pool.apply_async(process_card, args=(coordinate,
                                                          prediction))
            results.append(result)

            # Sleep for 1 minute after every 5 iterations
            if (idx + 1) % 5 == 0:
                logger.info(f"Sleeping for 20 sec after {idx + 1} ",
                            "iterations..")
                time.sleep(20)

        # Collect all results
        for result in results:
            card_data = result.get()
            if card_data:
                cards_data.append(card_data)
    return cards_data


if __name__ == "__main__":
    predict(Path("34.png"))
