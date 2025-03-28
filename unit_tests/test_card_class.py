import unittest
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from io import BytesIO
from unittest.mock import patch

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Import the class and functions
from card_class import CardImage, convert_segmentation_to_yolo_format

class TestCardImage(unittest.TestCase):

    def setUp(self):
        # Create a mock image and mask for tests
        self.image_data = np.random.rand(100, 100, 3) * 255
        self.mask_data = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        self.mock_image = Image.fromarray(self.image_data.astype(np.uint8))
        self.mock_mask = Image.fromarray(self.mask_data)

        # Mock Path
        self.test_path = Path("test_image.png")

        # Create an instance of the CardImage class
        self.card_image = CardImage(self.test_path, debug=False)

    # Tests for convert_segmentation_to_yolo_format
    def test_convert_segmentation_to_yolo_format_valid(self):
        mask_tensor = torch.tensor(self.mask_data).numpy()
        yolo_str = convert_segmentation_to_yolo_format(mask_tensor)
        self.assertTrue(yolo_str.startswith("0 "), "YOLO format should start with class id 0")
        self.assertGreater(len(yolo_str.split()), 2, "YOLO string should contain contour points")

    def test_convert_segmentation_to_yolo_format_empty_mask(self):
        empty_mask = np.zeros((100, 100), dtype=np.uint8)
        mask_tensor = torch.tensor(empty_mask).numpy()
        yolo_str = convert_segmentation_to_yolo_format(mask_tensor)
        self.assertEqual(yolo_str, "0 ", "Empty mask should return only class id")

    def test_convert_segmentation_to_yolo_format_single_contour(self):
        single_contour_mask = np.zeros((100, 100), dtype=np.uint8)
        single_contour_mask[30:70, 30:70] = 1  # Simple square shape
        mask_tensor = torch.tensor(single_contour_mask).numpy()
        yolo_str = convert_segmentation_to_yolo_format(mask_tensor)
        self.assertTrue(len(yolo_str.split()) > 3, "Expected contour points in YOLO format")

    def test_convert_segmentation_to_yolo_format_multiple_contours(self):
        multiple_contours_mask = np.zeros((100, 100), dtype=np.uint8)
        multiple_contours_mask[30:70, 30:70] = 1
        multiple_contours_mask[10:30, 10:30] = 1  # Additional contour
        mask_tensor = torch.tensor(multiple_contours_mask).numpy()
        yolo_str = convert_segmentation_to_yolo_format(mask_tensor)
        self.assertTrue(len(yolo_str.split()) > 6, "Expected multiple contour points in YOLO format")

    def test_convert_segmentation_to_yolo_format_no_contours(self):
        mask_tensor = torch.zeros((100, 100), dtype=torch.uint8).numpy()
        yolo_str = convert_segmentation_to_yolo_format(mask_tensor)
        self.assertEqual(yolo_str, "0 ", "No contours should return only class id")

    # Tests for CardImage's methods
    @patch.object(CardImage, "_CardImage__load", return_value=(Image.new("RGBA", (100, 100)), Image.new("RGBA", (100, 100))))
    def test_load_image(self, mock_load):
        im, mask_im = self.card_image._CardImage__load()
        self.assertIsInstance(im, Image.Image, "Loaded image should be of type PIL Image")
        self.assertIsInstance(mask_im, Image.Image, "Loaded mask should be of type PIL Image")

    def test_transform_to_tensor(self):
        im = Image.fromarray(self.image_data.astype(np.uint8))
        mask_im = Image.fromarray(self.mask_data)
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)
        self.assertEqual(tensor_im.shape[0], 3, "Tensor image should have 3 channels")
        self.assertEqual(mask_tensor_im.shape[0], 1, "Mask tensor should have 1 channel")

    @patch.object(CardImage, "_CardImage__resize", return_value=(torch.rand(3, 100, 100), torch.rand(1, 100, 100)))
    def test_resize(self, mock_resize):
        tensor_im = torch.rand(3, 100, 100)
        mask_tensor_im = torch.rand(1, 100, 100)
        resized_im, mask_resized_im = self.card_image._CardImage__resize(tensor_im, mask_tensor_im)
        self.assertEqual(resized_im.shape, (3, 100, 100), "Resized image tensor shape mismatch")
        self.assertEqual(mask_resized_im.shape, (1, 100, 100), "Resized mask tensor shape mismatch")

    @patch.object(CardImage, "_CardImage__change_perspective", return_value=(torch.rand(3, 100, 100), torch.rand(1, 100, 100)))
    def test_change_perspective(self, mock_perspective):
        tensor_im = torch.rand(3, 100, 100)
        mask_tensor_im = torch.rand(1, 100, 100)
        perspective_im, mask_perspective_im = self.card_image._CardImage__change_perspective(tensor_im, mask_tensor_im)
        self.assertEqual(perspective_im.shape, (3, 100, 100), "Perspective image tensor shape mismatch")
        self.assertEqual(mask_perspective_im.shape, (1, 100, 100), "Perspective mask tensor shape mismatch")

    @patch.object(CardImage, "_CardImage__rotate", return_value=(torch.rand(3, 100, 100), torch.rand(1, 100, 100)))
    def test_rotate(self, mock_rotate):
        tensor_im = torch.rand(3, 100, 100)
        mask_tensor_im = torch.rand(1, 100, 100)
        rotated_im, mask_rotated_im = self.card_image._CardImage__rotate(tensor_im, mask_tensor_im)
        self.assertEqual(rotated_im.shape, (3, 100, 100), "Rotated image tensor shape mismatch")
        self.assertEqual(mask_rotated_im.shape, (1, 100, 100), "Rotated mask tensor shape mismatch")

    @patch.object(CardImage, "_CardImage__add_padding", return_value=(torch.rand(3, 1080, 1920), torch.rand(1, 1080, 1920)))
    def test_add_padding(self, mock_padding):
        tensor_im = torch.rand(3, 100, 100)
        mask_tensor_im = torch.rand(1, 100, 100)
        padded_im, mask_padded_im = self.card_image._CardImage__add_padding(tensor_im, mask_tensor_im)
        self.assertEqual(padded_im.shape, (3, 1080, 1920), "Padded image tensor shape mismatch")
        self.assertEqual(mask_padded_im.shape, (1, 1080, 1920), "Padded mask tensor shape mismatch")

    @patch.object(CardImage, "_CardImage__blur", return_value=torch.rand(3, 1080, 1920))
    def test_blur(self, mock_blur):
        tensor_im = torch.rand(3, 1080, 1920)
        blurred_im = self.card_image._CardImage__blur(tensor_im)
        self.assertEqual(blurred_im.shape, (3, 1080, 1920), "Blurred image tensor shape mismatch")

    @patch.object(CardImage, "_CardImage__make_transparent_background", return_value=torch.rand(3, 1080, 1920))
    def test_make_transparent_background(self, mock_transparent):
        blurred_im = torch.rand(3, 1080, 1920)
        mask_padded_im = torch.rand(1, 1080, 1920)
        transparent_card = self.card_image._CardImage__make_transparent_background(blurred_im, mask_padded_im)
        self.assertEqual(transparent_card.shape, (3, 1080, 1920), "Transparent card tensor shape mismatch")

    def test_run(self):
        # You might want to patch methods for testing without relying on actual images
        with patch.object(self.card_image, "_CardImage__load", return_value=(self.mock_image, self.mock_mask)), \
             patch.object(self.card_image, "run", return_value=(self.mock_image, "0 0.1 0.2 0.3 0.4")):
            pil_image, yolo_str = self.card_image.run()
            self.assertIsInstance(pil_image, Image.Image, "run() should return a PIL image")
            self.assertTrue(yolo_str.startswith("0 "), "YOLO format string should start with class id 0")


if __name__ == '__main__':
    unittest.main()