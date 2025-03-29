import unittest
from unittest.mock import MagicMock
import numpy as np
from pydantic import ValidationError
import sys
import os

import torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from shapely import Polygon
from ultralytics.engine.results import Results
import torchvision.transforms.functional as TF

from find_cards import ImagePrediction, ImageMatch, perspective_transform, get_all_card_images




class TestImageModels(unittest.TestCase):

    def test_image_prediction_valid_data(self):
        # Test with valid data
        data = {"mtg_card_name": "Test Card", "probability": 0.98}
        image_pred = ImagePrediction(**data)
        
        self.assertEqual(image_pred.mtg_card_name, "Test Card")
        self.assertEqual(image_pred.probability, 0.98)

    def test_image_prediction_missing_field(self):
        # Test missing field (probability)
        data = {"mtg_card_name": "Test Card"}
        with self.assertRaises(ValidationError):
            ImagePrediction(**data)

    def test_image_prediction_invalid_probability(self):
        # Test invalid probability (string instead of float)
        data = {"mtg_card_name": "Test Card", "probability": "invalid"}
        with self.assertRaises(ValidationError):
            ImagePrediction(**data)

    def test_image_match_valid_data(self):
        # Test with valid data
        data = {"idx": 1, "probability": 0.95}
        image_match = ImageMatch(**data)
        
        self.assertEqual(image_match.idx, 1)
        self.assertEqual(image_match.probability, 0.95)

    def test_image_match_missing_field(self):
        # Test missing field (probability)
        data = {"idx": 1}
        with self.assertRaises(ValidationError):
            ImageMatch(**data)

    def test_image_match_invalid_idx(self):
        # Test invalid idx (string instead of int)
        data = {"idx": "invalid", "probability": 0.95}
        with self.assertRaises(ValidationError):
            ImageMatch(**data)



class TestPerspectiveTransform(unittest.TestCase):

    def test_perspective_transform_valid(self):
        # Mocking the Results object from YOLO prediction
        mock_prediction = MagicMock(spec=Results)
        mock_prediction.orig_img = np.ones((256, 256, 3))  # Mocking an image (256x256 with 3 channels)

        # Mocking card_coords and normalized_frame (Polygon)
        card_coords = [(0, 0), (1, 0), (1, 1), (0, 1)]  # Simple square coords
        normalized_frame = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

        # Mocking the perspective transform function (TF.perspective)
        with unittest.mock.patch('torchvision.transforms.functional.perspective') as mock_perspective:
            mock_perspective.return_value = torch.ones((3, 256, 256))  # Return a tensor as output (mocked perspective transform)

            result = perspective_transform(mock_prediction, card_coords, normalized_frame, 0)

            # Check if result is a tensor
            self.assertIsInstance(result, torch.Tensor)
            self.assertEqual(result.shape, torch.Size([3, 256, 256]))  # Assuming it returns a 3x256x256 tensor

    def test_perspective_transform_empty_coords(self):
        # Test with empty coordinates (edge case)
        mock_prediction = MagicMock(spec=Results)
        mock_prediction.orig_img = np.ones((256, 256, 3))

        card_coords = []  # Empty coordinates
        normalized_frame = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

        with self.assertRaises(IndexError):  # Should raise an error due to empty coordinates
            perspective_transform(mock_prediction, card_coords, normalized_frame, 0)

    def test_perspective_transform_invalid_frame(self):
        # Test with invalid frame (e.g., not a square or bad input data)
        mock_prediction = MagicMock(spec=Results)
        mock_prediction.orig_img = np.ones((256, 256, 3))

        card_coords = [(0, 0), (1, 0), (1, 1)]  # Invalid coordinates (not a closed polygon)
        normalized_frame = Polygon([(0, 0), (1, 0), (1, 1)])  # Invalid Polygon (not closed)

        with self.assertRaises(ValueError):  # Expecting an error when passed invalid data
            perspective_transform(mock_prediction, card_coords, normalized_frame, 0)



class TestGetAllCardImages(unittest.TestCase):

    def test_get_all_card_images_valid(self):
        # Mocking the Results object from YOLO prediction
        mock_prediction = MagicMock(spec=Results)
        mock_prediction.orig_img = np.ones((256, 256, 3))  # Mocking an image (256x256 with 3 channels)

        # Mocking clean_poly (Polygon) and normalized_frame (box)
        clean_poly = MagicMock(spec=Polygon)
        clean_poly.minimum_rotated_rectangle = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        clean_poly.area = 1
        clean_poly.is_empty = False

        # Mocking the perspective_transform function
        with unittest.mock.patch('find_cards.perspective_transform') as mock_perspective_transform:
            # Mocking perspective transform to return a torch tensor
            mock_perspective_transform.return_value = torch.ones((3, 256, 256))

            # Run the function
            all_cards_rotated, final_card = get_all_card_images(clean_poly, mock_prediction)

            # Check if the perspective_transform was called 4 times
            self.assertEqual(mock_perspective_transform.call_count, 4)

            # Verify the returned result (should be a list of torch tensors)
            self.assertIsInstance(all_cards_rotated, list)
            self.assertGreater(len(all_cards_rotated), 0)
            self.assertIsInstance(all_cards_rotated[0], torch.Tensor)
            self.assertEqual(all_cards_rotated[0].shape, torch.Size([3, 1, 1]))  # Assuming this shape

            # Verify that the final_card is also a tensor
            self.assertIsInstance(final_card, torch.Tensor)
            self.assertEqual(final_card.shape, torch.Size([3, 256, 256]))  # Assuming this shape

    def test_get_all_card_images_empty_poly(self):
        # Test with empty polygon (edge case)
        mock_prediction = MagicMock(spec=Results)
        mock_prediction.orig_img = np.ones((256, 256, 3))  # Mocking an image (256x256 with 3 channels)

        clean_poly = MagicMock(spec=Polygon)
        clean_poly.minimum_rotated_rectangle = Polygon([])  # Invalid, empty Polygon

        with self.assertRaises(ValueError):  # Expecting error due to invalid Polygon
            get_all_card_images(clean_poly, mock_prediction)

    def test_get_all_card_images_invalid_crop_data(self):
        # Test with invalid crop data (edge case)
        mock_prediction = MagicMock(spec=Results)
        mock_prediction.orig_img = np.ones((256, 256, 3))  # Mocking an image (256x256 with 3 channels)

        clean_poly = MagicMock(spec=Polygon)
        clean_poly.minimum_rotated_rectangle = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

        # Mock the perspective_transform to return a tensor
        with unittest.mock.patch('find_cards.perspective_transform') as mock_perspective_transform:
            mock_perspective_transform.return_value = torch.ones((3, 256, 256))

            # Simulate invalid cropping data by patching TF.crop to raise an error
            with unittest.mock.patch('torchvision.transforms.functional.crop') as mock_crop:
                mock_crop.side_effect = ValueError("Invalid crop data")
                
                with self.assertRaises(ValueError):  # Expecting error during crop
                    get_all_card_images(clean_poly, mock_prediction)


if __name__ == '__main__':
    unittest.main()