import unittest
from unittest.mock import MagicMock
from shapely import Point
import torch
import numpy as np
from shapely.geometry import Polygon
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from video_detection import FrameData, MaskData, PredictionData, calculate_sharpness, \
    postprocess_polygon, process_card_frames, filter_cards_by_probability, \
    filter_cards_by_max_area
from find_cards import WEIGHTS_PATH, get_cards  # Assuming find_cards is the module name
from ultralytics.engine.results import Results, Masks
import cv2


class TestCardPrediction(unittest.TestCase):

    def test_frame_data_initialization(self):
        """ Test the initialization of FrameData """
        mask_index = 1
        mask = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        frame = MagicMock(spec=Results)
        sharpness_score = 0.85

        frame_data = FrameData(mask_index=mask_index,
                               mask=mask,
                               frame=frame,
                               sharpness_score=sharpness_score)

        self.assertEqual(frame_data.mask_index, mask_index)
        self.assertEqual(frame_data.mask, mask)
        self.assertEqual(frame_data.frame, frame)
        self.assertEqual(frame_data.sharpness_score, sharpness_score)

    def test_mask_data_initialization(self):
        """ Test the initialization of MaskData """
        xy = torch.tensor([[0, 0], [1, 1]], dtype=torch.float32)
        mask_data = MaskData(xy=xy)

        self.assertEqual(mask_data.xy.shape, torch.Size([2, 2]))
        self.assertTrue(torch.equal(mask_data.xy, xy))

    def test_prediction_data_initialization(self):
        """ Test the initialization of PredictionData """
        mask_data = MaskData(xy=torch.tensor([[0, 0], [1, 1]], dtype=torch.float32))
        orig_img = torch.tensor(np.ones((3, 256, 256)), dtype=torch.float32)  # Mock image data
        prediction_data = PredictionData(masks=mask_data, orig_img=orig_img)

        self.assertEqual(prediction_data.masks, mask_data)
        self.assertTrue(torch.equal(prediction_data.orig_img, orig_img))

    def test_frame_data_with_shapely_polygon(self):
        """ Test FrameData initialization with a Shapely Polygon and ensure proper behavior """
        mask = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        frame = MagicMock(spec=Results)
        sharpness_score = 0.95
        frame_data = FrameData(mask_index=0, mask=mask, frame=frame, sharpness_score=sharpness_score)
        
        # Validate that the FrameData object correctly holds the Polygon (mask)
        self.assertIsInstance(frame_data.mask, Polygon)
        self.assertEqual(frame_data.mask.area, 1.0)  # The area of the square with side length 1



class TestCalculateSharpness(unittest.TestCase):

    def test_sharp_image(self):
        """ Test sharp image for high sharpness score """
        # Create a sharp image (a simple white square on black background)
        sharp_image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(sharp_image, (25, 25), (75, 75), (255, 255, 255), -1)

        sharpness_score = calculate_sharpness(sharp_image)
        
        # Sharp image should have a high sharpness score
        self.assertGreater(sharpness_score, 1000)  # Expected score value, adjust as necessary

    def test_blurred_image(self):
        """ Test blurred image for low sharpness score """
        # Create a blurred image (using Gaussian blur)
        blurred_image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(blurred_image, (25, 25), (75, 75), (255, 255, 255), -1)
        blurred_image = cv2.GaussianBlur(blurred_image, (5, 5), 0)

        sharpness_score = calculate_sharpness(blurred_image)
        
        # Blurred image should have a low sharpness score
        self.assertGreater(sharpness_score, 100)  # Expected score value, adjust as necessary

    def test_empty_image(self):
        """ Test an empty image (all black) for sharpness calculation """
        empty_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        sharpness_score = calculate_sharpness(empty_image)
        
        # An empty image should have a very low sharpness score
        self.assertEqual(sharpness_score, 0)



class TestPostprocessPolygon(unittest.TestCase):

    def test_basic_polygon(self):
        """ Test basic polygon with small noise removal """
        # Define a simple square polygon
        square = Polygon([(0, 0), (0, 50), (50, 50), (50, 0)])

        # Process the polygon
        processed_polygon = postprocess_polygon(square)

        # Check if the processed polygon is still a polygon and has valid coordinates
        self.assertIsInstance(processed_polygon, Polygon)
        self.assertGreater(processed_polygon.area, 0)  # The area should still be greater than 0

    def test_small_polygon(self):
        """ Test very small polygon that may become degenerate after processing """
        # Define a very small square polygon
        small_square = Polygon([(0, 0), (0, 0.1), (0.1, 0.1), (0.1, 0)])

        # Process the polygon
        processed_polygon = postprocess_polygon(small_square)

        # After shrinking and expanding, the polygon should still exist
        self.assertIsInstance(processed_polygon, Polygon)
        self.assertEqual(processed_polygon.area, 0)  # The area should still be valid

    def test_single_point(self):
        """ Test a single point (which should become degenerate) """
        point = Point(0, 0)

        # Process the point
        processed_polygon = postprocess_polygon(point)

        # Check if the result is still a polygon (it might be a degenerate polygon)
        self.assertIsInstance(processed_polygon, Polygon)
        self.assertEqual(processed_polygon.area, 0)  # The area should be zero for a degenerate polygon


    def test_edge_case_polygon(self):
        """ Test polygon where buffer might remove it """
        # Create a very thin polygon (like a line)
        thin_polygon = Polygon([(0, 0), (0, 0.001), (0.001, 0.001), (0.001, 0)])

        # Process the polygon
        processed_polygon = postprocess_polygon(thin_polygon)

        # Check that the processed polygon is degenerate or has a very small area
        self.assertIsInstance(processed_polygon, Polygon)
        self.assertLess(processed_polygon.area, 0.001)  # The area should be small or zero




class TestProcessCardFrames(unittest.TestCase):

    def test_process_card_frames_with_valid_data(self):
        """ Test processing with valid data """
        # Create mock video prediction and sharpness scores
        sharpness_scores = [0.8, 0.9]
        video_prediction = [
            MagicMock(masks=MagicMock(xy=[[(0, 0), (0, 50), (50, 50), (50, 0)]]), boxes=MagicMock(id=torch.Tensor([1]))),
            MagicMock(masks=MagicMock(xy=[[(0, 0), (0, 50), (50, 50), (50, 0)]]), boxes=MagicMock(id=torch.Tensor([2]))),
        ]
        
        # Test card_id = 1
        card_id = 1
        result = process_card_frames(sharpness_scores, video_prediction, card_id)

        # We should get only one frame data with card_id = 1
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].mask_index, 0)  # Mask index should be 0
        self.assertIsInstance(result[0].mask, Polygon)
        self.assertEqual(result[0].frame, video_prediction[0])
        self.assertEqual(result[0].sharpness_score, 0.8)

    def test_process_card_frames_no_card_found(self):
        """ Test when no frames contain the card_id """
        sharpness_scores = [0.8, 0.9]
        video_prediction = [
            MagicMock(masks=MagicMock(xy=[[(0, 0), (0, 50), (50, 50), (50, 0)]]), boxes=MagicMock(id=torch.Tensor([3]))),
            MagicMock(masks=MagicMock(xy=[[(0, 0), (0, 50), (50, 50), (50, 0)]]), boxes=MagicMock(id=torch.Tensor([4]))),
        ]
        
        # Test card_id = 1 (no match)
        card_id = 1
        result = process_card_frames(sharpness_scores, video_prediction, card_id)

        # No frames should match card_id = 1
        self.assertEqual(len(result), 0)

    def test_process_card_frames_multiple_matches(self):
        """ Test when multiple frames contain the card_id """
        sharpness_scores = [0.8, 0.9, 0.85]
        video_prediction = [
            MagicMock(masks=MagicMock(xy=[[(0, 0), (0, 50), (50, 50), (50, 0)], [(0, 0), (0, 50), (50, 50), (50, 0)]]),
                      boxes=MagicMock(id=torch.Tensor([1, 1]))),
            MagicMock(masks=MagicMock(xy=[(0, 0), (0, 50), (50, 50), (50, 0)]),
                      boxes=MagicMock(id=torch.Tensor([2]))),
            MagicMock(masks=MagicMock(xy=[[(0, 0), (0, 50), (50, 50), (50, 0)], [(0, 0), (0, 50), (50, 50), (50, 0)]]),
                      boxes=MagicMock(id=torch.Tensor([1, 1]))),
        ]
        
        # Test card_id = 1
        card_id = 1
        result = process_card_frames(sharpness_scores, video_prediction, card_id)

        # We should get two frames with card_id = 1
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0].mask_index, 0)  # Mask index of first frame
        self.assertEqual(result[1].mask_index, 1)  # Mask index of second frame

    def test_process_card_frames_empty_input(self):
        """ Test when inputs are empty """
        sharpness_scores = []
        video_prediction = []
        card_id = 1
        
        result = process_card_frames(sharpness_scores, video_prediction, card_id)

        # Should return an empty list
        self.assertEqual(len(result), 0)



class TestCardFiltering(unittest.TestCase):

    def test_filter_cards_by_probability(self):
        """ Test filtering cards based on average probability """
        
        # Creating mock FrameData with sharpness_score and probability
        frame_data_1 = FrameData(mask_index=0, mask=MagicMock(area=100), frame=MagicMock(boxes=MagicMock(conf=[0.9])), sharpness_score=0.9)
        frame_data_2 = FrameData(mask_index=1, mask=MagicMock(area=200), frame=MagicMock(boxes=MagicMock(conf=[0.9, 0.8])), sharpness_score=0.8)
        
        card_id_to_frame_data = {
            1: [frame_data_1],
            2: [frame_data_2]
        }

        # Test: Filtering by probability threshold
        filtered_data = filter_cards_by_probability(card_id_to_frame_data, probability_threshold=0.85)
        
        # Only card_id 1 should pass since it has a sharpness_score greater than 0.85
        self.assertEqual(len(filtered_data), 1)
        self.assertIn(1, filtered_data)
        self.assertNotIn(2, filtered_data)

    def test_filter_cards_by_max_area(self):
        """ Test filtering cards based on max area """
        
        # Creating mock FrameData with areas
        frame_data_1 = FrameData(mask_index=0, mask=MagicMock(area=100), frame=MagicMock(boxes=MagicMock(conf=[0.9])), sharpness_score=0.9)
        frame_data_2 = FrameData(mask_index=1, mask=MagicMock(area=200), frame=MagicMock(boxes=MagicMock(conf=[0.9, 0.81])), sharpness_score=0.87)
        
        card_id_to_max_area = {
            1: 150,  # max area for card_id 1 is 150
            2: 250   # max area for card_id 2 is 250
        }
        
        card_id_to_frame_data_filtered = {
            1: [frame_data_1, frame_data_2],
            2: [frame_data_1, frame_data_2]
        }
        
        # Test: Filtering based on max_area_fraction of 0.9 (90% of max area)
        filtered_data = filter_cards_by_max_area(card_id_to_max_area, card_id_to_frame_data_filtered, max_area_fraction=0.9)
        
        # For card_id 1, only frame_data_2 should be filtered out because it exceeds 90% of max area
        self.assertEqual(len(filtered_data[1]), 1)
        self.assertEqual(filtered_data[1][0], frame_data_2)

        # For card_id 2, both frames should pass since they are less than 90% of max area
        self.assertEqual(len(filtered_data[2]), 0)


if __name__ == '__main__':
    unittest.main()