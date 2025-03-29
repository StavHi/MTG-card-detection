from pathlib import Path
from typing import Dict, List, NamedTuple
import concurrent
import cv2
import numpy as np
from ultralytics import YOLO
from shapely import Polygon
from ultralytics.engine.results import Results
import torch
import itertools
import logging

from find_cards import WEIGHTS_PATH, get_cards


DEBUG = True


logger = logging.getLogger("Video Detection")


class FrameData(NamedTuple):
    mask_index: int
    mask: Polygon
    frame: Results
    sharpness_score: float


class MaskData(NamedTuple):
    xy: torch.tensor


class PredictionData(NamedTuple):
    masks: MaskData
    orig_img: torch.tensor


# Function to calculate image sharpness using the variance of the Laplacian
def calculate_sharpness(image):
    logger.info("Calculating sharpness scores")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var


def postprocess_polygon(polygon: Polygon) -> Polygon:
    "Removing small noise from the Polygon"
    return polygon.buffer(-20).buffer(20)


def process_card_frames(sharpness_scores: List[float], video_prediction: List,
                        card_id: int) -> List[FrameData]:
    """
    Filters all the images that contain the card_id, and converts the
    given infromation of the frame to FrameData object.
    """
    return [FrameData(i, postprocess_polygon(Polygon(result.masks.xy[i])),
                      result, sharpness_score) for sharpness_score, result in
            zip(sharpness_scores, video_prediction) for i, curr_id
            in enumerate(result.boxes.id.numpy()) if curr_id == card_id]


def get_card_avg_probability(card_data: List[FrameData]) -> float:
    return np.average([frame_data.frame.boxes.conf[frame_data.mask_index]
                       for frame_data in card_data])


def filter_cards_by_probability(
        card_id_to_frame_data: Dict[int, List[FrameData]],
        probability_threshold: float = 0.85) -> \
            Dict[int, List[FrameData]]:
    return {card_id: card_data for card_id, card_data in
            card_id_to_frame_data.items() if
            get_card_avg_probability(card_data) > probability_threshold}


def filter_cards_by_max_area(
        card_id_to_max_area: Dict[int, float],
        card_id_to_frame_data_filtered: Dict[int, List[FrameData]],
        max_area_fraction: float = 0.9) -> Dict[int, List[FrameData]]:
    """
    For each card, filters frames that contain the card,
    but their area is much lower then the max area that can be found in
    all the frames. (to get the least truncated card images)
    """
    return {card_id:
            [x for x in mask_and_frame if
             x.mask.area > max_area_fraction * card_id_to_max_area[card_id]]
            for card_id, mask_and_frame
            in card_id_to_frame_data_filtered.items()}


def get_card_id_to_frame_data(video_prediction: List) -> Dict[int, FrameData]:
    """
    Given the video prediction, find all the different cards in the video,
    And returns a dictionary that maps the card id to the best frame that
    contains it.
    """
    card_ids = set(itertools.chain.from_iterable(
        [result.boxes.id.numpy().astype(int) for result in video_prediction]))
    sharpness_scores = [calculate_sharpness(x.orig_img) for x in
                        video_prediction]
    sharpness_scores = np.array(sharpness_scores) / max(sharpness_scores)
    card_id_to_frame_data = {
        card_id: process_card_frames(sharpness_scores, video_prediction,
                                     card_id) for card_id in card_ids}
    # Filter out cards by avg probablity:
    card_id_to_frame_data_filtered = filter_cards_by_probability(
        card_id_to_frame_data)
    card_id_to_max_area = {
        card_id: max(mask_and_frame, key=lambda mask_and_frame:
                     mask_and_frame.mask.area).mask.area for card_id,
        mask_and_frame in card_id_to_frame_data_filtered.items()}
    card_id_to_sorted_areas_filtered = filter_cards_by_max_area(
        card_id_to_max_area, card_id_to_frame_data_filtered)
    # Filter blurry frames
    return {k: max(v, key=lambda y: y.sharpness_score)
            for k, v in card_id_to_sorted_areas_filtered.items() if len(v) > 0}


def process_card_data(card_id, frame_data):
    """
    Helper function to process card data in parallel using processes.
    It will process each card's frame and return the prediction results.
    """
    logger.info("Processing the data of the frame for each card.")
    # YOLO works with BGR, so changing it to RGB.
    prediction_data = PredictionData(
        MaskData([frame_data.frame.masks.xy[frame_data.mask_index]]),
        cv2.cvtColor(frame_data.frame.orig_img, cv2.COLOR_BGR2RGB)
    )
    return get_cards(prediction_data)


def predict_video(video_path: Path) -> List[Dict]:
    """
    Given a video find the data of all the cards that are contained in it,
    Using Scryfall API and Gemini model.
    """
    model = YOLO(WEIGHTS_PATH)
    video_prediction = model.track(video_path, show=True)
    logger.info("Pre processing the mask data for each frame in the video")
    card_id_to_best_frame_data = get_card_id_to_frame_data(video_prediction)

    cards_data = []
    # Using ProcessPoolExecutor for multi-processing the card processing
    with concurrent.futures.ProcessPoolExecutor() as executor:
        # Submit all the card processing tasks in parallel
        future_to_card = {
            executor.submit(process_card_data, card_id, frame_data): card_id
            for card_id, frame_data in card_id_to_best_frame_data.items()
        }
        # Collect results as they are completed
        for future in concurrent.futures.as_completed(future_to_card):
            card_id = future_to_card[future]
            try:
                result = future.result()
                cards_data.extend(result)
            except Exception as exc:
                logger.error(f"Card processing for card_id {card_id} "
                             "generated an exception: {exc}")

    return cards_data


if __name__ == "__main__":
    predict_video(Path("test1.mp4"))
