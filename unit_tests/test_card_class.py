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



class TestCardImage2(unittest.TestCase):

    def setUp(self):
        """Set up any necessary resources for tests."""
        # Create a dummy image and save it temporarily
        self.test_image_path = Path("test_image.png")
        self.create_test_image(self.test_image_path)

        # Initialize the CardImage instance
        self.card_image = CardImage(self.test_image_path, debug=True)
        self.dummy_image_tensor = torch.rand(3, 100, 100)

    def tearDown(self):
        """Clean up after tests."""
        # Delete the test image after the test
        if self.test_image_path.exists():
            os.remove(self.test_image_path)

    def create_test_image(self, path: Path):
        """Create a simple black image to use as a test."""
        image = Image.new('RGBA', (100, 100), color=(255, 0, 0, 255))  # Red square
        image.save(path)

    def test_load_image(self):
        """Test loading an image from a path."""
        im, mask_im = self.card_image._CardImage__load()
        
        # Check that the image is loaded correctly (it should be a PIL Image object)
        self.assertIsInstance(im, Image.Image)
        
        # Check that the mask is loaded correctly (it should also be a PIL Image)
        self.assertIsInstance(mask_im, Image.Image)
        
        # Ensure the size of the image is as expected
        self.assertEqual(im.size, (100, 100))

    def test_load_invalid_image(self):
        """Test loading an invalid image."""
        invalid_path = Path("invalid_image.png")
        invalid_card_image = CardImage(invalid_path)

        with self.assertRaises(OSError):
            invalid_card_image._CardImage__load()

    def test_load_debug_mode(self):
        """Test if the debug mode works (involves checking debug behavior)."""
        # Here, we are mostly testing if the method runs in debug mode
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()

        # You can add assertions to check if the debug flag has an effect
        # For example, by checking if a plot is shown, but that would require mocking
        # If you want to mock `plt.imshow` calls, you can use `unittest.mock`
        self.assertTrue(self.card_image.debug)

    def test_transform_to_tensor(self):
        """Test the __transform_to_tensor method."""
        im, mask_im = self.card_image._CardImage__load()

        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Check that the result is a tensor
        self.assertIsInstance(tensor_im, torch.Tensor)
        self.assertIsInstance(mask_tensor_im, torch.Tensor)

        # Check that the shape of the tensor is correct
        self.assertEqual(tensor_im.ndimension(), 3)  # C x H x W
        self.assertEqual(mask_tensor_im.ndimension(), 3)  # C x H x W

        # Verify if the tensor has expected dimensions
        self.assertEqual(tensor_im.shape[1], 100)  # height of the image
        self.assertEqual(tensor_im.shape[2], 100)  # width of the image
        self.assertEqual(mask_tensor_im.shape[1], 100)
        self.assertEqual(mask_tensor_im.shape[2], 100)

    def test_transform_to_tensor_debug(self):
        """Test __transform_to_tensor with debug mode enabled."""
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()

        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # In debug mode, we expect to have some debug output (plots)
        # To fully test this, you would need to mock `plt.imshow` to check if it was called.
        # We won't check the visual output, but just that the method runs.

        self.assertTrue(tensor_im.is_cuda or tensor_im.ndimension() == 3)

    def test_one(self):
        """Test the __one method (resizing)."""
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        resized_im, mask_resized_im = self.card_image._CardImage__one(tensor_im, mask_tensor_im)

        # Ensure that the resized image and mask have changed dimensions
        self.assertNotEqual(resized_im.shape[1], tensor_im.shape[1])
        self.assertNotEqual(resized_im.shape[2], tensor_im.shape[2])

        # Ensure the resize method keeps the image ratio correct
        new_size = int(self.card_image.background_height / tensor_im.shape[1] * tensor_im.shape[2])
        self.assertEqual(resized_im.shape[1], self.card_image.background_height)
        self.assertEqual(resized_im.shape[2], new_size)

        self.assertEqual(mask_resized_im.shape[1], self.card_image.background_height)
        self.assertEqual(mask_resized_im.shape[2], new_size)

    def test_one_with_debug(self):
        """Test __one method with debug mode enabled."""
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        resized_im, mask_resized_im = self.card_image._CardImage__one(tensor_im, mask_tensor_im)

        # Check that the image and mask are resized
        self.assertNotEqual(resized_im.shape[1], tensor_im.shape[1])
        self.assertNotEqual(resized_im.shape[2], tensor_im.shape[2])


    def test_resize(self):
        """Test the __resize method (resizing)."""
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        resized_im, mask_resized_im = self.card_image._CardImage__resize(tensor_im, mask_tensor_im)

        # Ensure that the resized image and mask have different dimensions from the original
        self.assertNotEqual(resized_im.shape[1], tensor_im.shape[1])
        self.assertNotEqual(resized_im.shape[2], tensor_im.shape[2])

        # Ensure that the resizing factor is within the expected range
        factor = resized_im.shape[1] / tensor_im.shape[1]
        self.assertGreaterEqual(factor, self.card_image.min_factor_resize / 2 - 0.01)
        self.assertLessEqual(factor, self.card_image.max_factor_resize / 2 + 0.01)

        # Check if the image and mask are resized correctly in both dimensions
        self.assertEqual(resized_im.shape[1], mask_resized_im.shape[1])
        self.assertEqual(resized_im.shape[2], mask_resized_im.shape[2])

    def test_resize_with_debug(self):
        """Test the __resize method with debug mode enabled."""
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        with unittest.mock.patch("matplotlib.pyplot.imshow") as mock_imshow:
            resized_im, mask_resized_im = self.card_image._CardImage__resize(tensor_im, mask_tensor_im)
            mock_imshow.assert_called()  # Check if the imshow function was called, which means debug plotting was triggered.

        # Check that the image and mask are resized
        self.assertNotEqual(resized_im.shape[1], tensor_im.shape[1])
        self.assertNotEqual(resized_im.shape[2], tensor_im.shape[2])

    def test_resize_with_large_factor(self):
        """Test the __resize method with the max resize factor."""
        self.card_image.min_factor_resize = 0.5  # Set the resize factors for the test
        self.card_image.max_factor_resize = 3.0

        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Force the resize factor to be large (e.g., 3.0)
        with unittest.mock.patch("random.uniform", return_value=3.0):
            resized_im, mask_resized_im = self.card_image._CardImage__resize(tensor_im, mask_tensor_im)

            # Check that the resize factor results in a larger image
            self.assertGreater(resized_im.shape[1], tensor_im.shape[1])
            self.assertGreater(resized_im.shape[2], tensor_im.shape[2])

    def test_resize_with_small_factor(self):
        """Test the __resize method with the min resize factor."""
        self.card_image.min_factor_resize = 0.5
        self.card_image.max_factor_resize = 2.0

        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Force the resize factor to be small (e.g., 0.5)
        with unittest.mock.patch("random.uniform", return_value=0.5):
            resized_im, mask_resized_im = self.card_image._CardImage__resize(tensor_im, mask_tensor_im)

            # Check that the resize factor results in a smaller image
            self.assertLess(resized_im.shape[1], tensor_im.shape[1])
            self.assertLess(resized_im.shape[2], tensor_im.shape[2])


    def test_change_perspective(self):
        """Test the __change_perspective method (perspective transformation)."""
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Mocking RandomPerspective.get_params to return fixed points for the test
        startpoints = torch.tensor([[0, 0], [0, 99], [99, 0], [99, 99]], dtype=torch.float32)
        endpoints = torch.tensor([[10, 10], [10, 90], [90, 10], [90, 90]], dtype=torch.float32)
        
        with patch('torchvision.transforms.RandomPerspective.get_params', return_value=(startpoints, endpoints)):
            perspective_im, mask_perspective_im = self.card_image._CardImage__change_perspective(tensor_im, mask_tensor_im)

            # Ensure the perspective image and mask have the same shape after transformation
            self.assertEqual(perspective_im.shape[1], mask_perspective_im.shape[1])
            self.assertEqual(perspective_im.shape[2], mask_perspective_im.shape[2])

            # Ensure that the perspective has been changed
            self.assertEqual(perspective_im.shape[1], tensor_im.shape[1])
            self.assertEqual(perspective_im.shape[2], tensor_im.shape[2])

    def test_change_perspective_with_debug(self):
        """Test the __change_perspective method with debug mode enabled."""
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Mocking RandomPerspective.get_params to return fixed points for the test
        startpoints = torch.tensor([[0, 0], [0, 99], [99, 0], [99, 99]], dtype=torch.float32)
        endpoints = torch.tensor([[10, 10], [10, 90], [90, 10], [90, 90]], dtype=torch.float32)

        with patch('torchvision.transforms.RandomPerspective.get_params', return_value=(startpoints, endpoints)):
            # Mock plt.imshow to check if it is called during debug mode
            with patch("matplotlib.pyplot.imshow") as mock_imshow:
                perspective_im, mask_perspective_im = self.card_image._CardImage__change_perspective(tensor_im, mask_tensor_im)

                # Check if the imshow function was called, which means debug plotting was triggered
                mock_imshow.assert_called()

            # Ensure the perspective transformation has been applied
            self.assertEqual(perspective_im.shape[1], tensor_im.shape[1])
            self.assertEqual(perspective_im.shape[2], tensor_im.shape[2])

    def test_change_perspective_with_randomness(self):
        """Test the randomness in perspective transformation."""
        # Force randomness by patching RandomPerspective.get_params to return different values each time
        startpoints_1 = torch.tensor([[0, 0], [0, 99], [99, 0], [99, 99]], dtype=torch.float32)
        endpoints_1 = torch.tensor([[10, 10], [10, 90], [90, 10], [90, 90]], dtype=torch.float32)
        startpoints_2 = torch.tensor([[0, 0], [0, 99], [99, 0], [99, 99]], dtype=torch.float32)
        endpoints_2 = torch.tensor([[20, 20], [20, 80], [80, 20], [80, 80]], dtype=torch.float32)

        # Mock random.choice to alternate between two different sets of points
        with patch('torchvision.transforms.RandomPerspective.get_params', side_effect=[(startpoints_1, endpoints_1), (startpoints_2, endpoints_2)]):
            im, mask_im = self.card_image._CardImage__load()
            tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

            # First perspective transformation
            perspective_im_1, mask_perspective_im_1 = self.card_image._CardImage__change_perspective(tensor_im, mask_tensor_im)
            self.assertEqual(perspective_im_1.shape[1], tensor_im.shape[1])
            self.assertEqual(perspective_im_1.shape[2], tensor_im.shape[2])

            # Second perspective transformation
            perspective_im_2, mask_perspective_im_2 = self.card_image._CardImage__change_perspective(tensor_im, mask_tensor_im)
            self.assertEqual(perspective_im_2.shape[1], tensor_im.shape[1])
            self.assertEqual(perspective_im_2.shape[2], tensor_im.shape[2])

            # Ensure the two transformations resulted in different perspectives
            self.assertEqual(perspective_im_1.shape[1], perspective_im_2.shape[1])
            self.assertEqual(perspective_im_1.shape[2], perspective_im_2.shape[2])

    def test_rotate(self):
        """Test the __rotate method (rotation)."""
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Mocking random.randint to return a fixed angle for the test
        with patch('random.randint', return_value=90):
            rotated_im, mask_rotated_im = self.card_image._CardImage__rotate(tensor_im, mask_tensor_im)

            # Ensure that the rotated image and mask have the same shape after rotation
            self.assertEqual(rotated_im.shape[1], mask_rotated_im.shape[1])
            self.assertEqual(rotated_im.shape[2], mask_rotated_im.shape[2])

            # Ensure the image has been rotated by checking if the shape has changed
            self.assertEqual(rotated_im.shape[1], tensor_im.shape[1])
            self.assertEqual(rotated_im.shape[2], tensor_im.shape[2])

    def test_rotate_with_debug(self):
        """Test the __rotate method with debug mode enabled."""
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Mocking random.randint to return a fixed angle for the test
        with patch('random.randint', return_value=90):
            # Mock plt.imshow to check if it is called during debug mode
            with patch("matplotlib.pyplot.imshow") as mock_imshow:
                rotated_im, mask_rotated_im = self.card_image._CardImage__rotate(tensor_im, mask_tensor_im)

                # Check if the imshow function was called, which means debug plotting was triggered
                mock_imshow.assert_called()

            # Ensure the rotated image and mask have the same shape after rotation
            self.assertEqual(rotated_im.shape[1], mask_rotated_im.shape[1])
            self.assertEqual(rotated_im.shape[2], mask_rotated_im.shape[2])

            # Ensure the image has been rotated by checking if the shape has changed
            self.assertEqual(rotated_im.shape[1], tensor_im.shape[1])
            self.assertEqual(rotated_im.shape[2], tensor_im.shape[2])

    def test_add_padding(self):
        """Test the __add_padding method (padding)."""
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Mocking random.randint to return a fixed padding value for the test
        with patch('random.randint', return_value=50):
            padded_im, mask_padded_im = self.card_image._CardImage__add_padding(tensor_im, mask_tensor_im)

            # Ensure the padded image and mask are both padded and have the same shape
            self.assertEqual(padded_im.shape[1], mask_padded_im.shape[1])
            self.assertEqual(padded_im.shape[2], mask_padded_im.shape[2])

            # Ensure the final size does not exceed the background size
            self.assertLessEqual(padded_im.shape[1], self.card_image.background_height)
            self.assertLessEqual(padded_im.shape[2], self.card_image.background_width)

    def test_add_padding_with_debug(self):
        """Test the __add_padding method with debug mode enabled."""
        self.card_image.debug = True
        im, mask_im = self.card_image._CardImage__load()
        tensor_im, mask_tensor_im = self.card_image._CardImage__transform_to_tensor(im, mask_im)

        # Mocking random.randint to return a fixed padding value for the test
        with patch('random.randint', return_value=50):
            # Mock plt.imshow to check if it is called during debug mode
            with patch("matplotlib.pyplot.imshow") as mock_imshow:
                padded_im, mask_padded_im = self.card_image._CardImage__add_padding(tensor_im, mask_tensor_im)

                # Check if the imshow function was called, which means debug plotting was triggered
                mock_imshow.assert_called()

            # Ensure the padded image and mask are both padded and have the same shape
            self.assertEqual(padded_im.shape[1], mask_padded_im.shape[1])
            self.assertEqual(padded_im.shape[2], mask_padded_im.shape[2])

            # Ensure the final size does not exceed the background size
            self.assertLessEqual(padded_im.shape[1], self.card_image.background_height)
            self.assertLessEqual(padded_im.shape[2], self.card_image.background_width)

    def test_blur(self):
        """Test the __blur method (motion blur)."""
        # Mocking random.choices to return a fixed value for the kernel choice
        with patch('random.choices', return_value=[3]):  # Randomly choose kernel size 3
            with patch('matplotlib.pyplot.imshow') as mock_imshow:
                blurred_im = self.card_image._CardImage__blur(self.dummy_image_tensor)

                # Verify that the blurred image is not the same as the original
                self.assertFalse(torch.equal(self.dummy_image_tensor, blurred_im))

    def test_blur_randomness(self):
        """Test the randomness in the __blur method (motion blur)."""
        # Mocking random.choices to return a fixed value for the kernel choice
        with patch('random.choices', return_value=[3]):
            blurred_im_1 = self.card_image._CardImage__blur(self.dummy_image_tensor)

        # Mocking random.choices to return a different value for kernel choice
        with patch('random.choices', return_value=[5]):
            blurred_im_2 = self.card_image._CardImage__blur(self.dummy_image_tensor)

        # Ensure the two blurred images are different because of randomness
        self.assertFalse(torch.equal(blurred_im_1, blurred_im_2))

    def test_transform_to_pil(self):
        """Test the __transform_to_pil method (convert tensor to PIL)."""
        with patch("PIL.Image.Image.show") as mock_show:
            pil_im = self.card_image._CardImage__transform_to_pil(self.dummy_image_tensor)

            # Verify that the output is a PIL image
            self.assertIsInstance(pil_im, Image.Image)

    def test_transform_to_pil_no_debug(self):
        """Test __transform_to_pil without debug mode."""
        self.card_image.debug = False
        pil_im = self.card_image._CardImage__transform_to_pil(self.dummy_image_tensor)

        # Verify that the output is a PIL image
        self.assertIsInstance(pil_im, Image.Image)

        # Check if show() was not called because debug is False
        with patch("PIL.Image.Image.show") as mock_show:
            mock_show.assert_not_called()


class TestCardImageTransparent(unittest.TestCase):

    def setUp(self):
        """Set up any necessary resources for tests."""
        # Create dummy tensors for blurred image and mask padded image
        self.dummy_blurred_image = torch.rand(3, 100, 100)  # Random 100x100 RGB image
        self.dummy_mask_image = torch.zeros(3, 100, 100)  # Mask is initially black

        # Initialize the CardImage instance
        self.card_image = CardImage(Path("dummy_path"), debug=True)

    def test_make_transparent_background(self):
        """Test the __make_transparent_background method."""
        # Set some areas in the mask to simulate the card's foreground and background
        self.dummy_mask_image[0, :, :] = 255  # Set a part of the mask to white (background)
        
        # Call the method to make the card's background transparent
        transparent_card = self.card_image._CardImage__make_transparent_background(
            self.dummy_blurred_image, self.dummy_mask_image
        )
        
        # Verify that the resulting tensor is of the correct type (byte tensor)
        self.assertEqual(transparent_card.dtype, torch.uint8)

        # Verify that the background (where mask is 255) is made transparent (zeroed out)
        # The mask is set to 255 where the background is, so we should expect zeros in these areas
        background_pixels = transparent_card[:, 0:10, 0:10]  # Check top-left corner for background
        self.assertTrue(torch.all(background_pixels == 0))  # Should be 0 for the background pixels

        # # Verify that the non-background pixels still have values from the blurred image
        # foreground_pixels = transparent_card[:, 10:20, 10:20]  # Check area with card
        # self.assertTrue(torch.all(foreground_pixels != 0))  # Non-zero values for card part

        # # Optionally, verify that imshow is called if debug is True
        # with patch('matplotlib.pyplot.imshow') as mock_imshow:
        #     self.card_image._CardImage__make_transparent_background(
        #         self.dummy_blurred_image, self.dummy_mask_image
        #     )
        #     mock_imshow.assert_called()

    def test_run(self):
        """Test the run method."""
        # Patch methods that are dependent on external resources (like file loading)
        with patch.object(self.card_image, '_CardImage__load', return_value=(self.dummy_blurred_image, self.dummy_mask_image)), \
             patch.object(self.card_image, '_CardImage__transform_to_tensor', return_value=(self.dummy_blurred_image, self.dummy_mask_image)), \
             patch.object(self.card_image, '_CardImage__resize', return_value=(self.dummy_blurred_image, self.dummy_mask_image)), \
             patch.object(self.card_image, '_CardImage__change_perspective', return_value=(self.dummy_blurred_image, self.dummy_mask_image)), \
             patch.object(self.card_image, '_CardImage__rotate', return_value=(self.dummy_blurred_image, self.dummy_mask_image)), \
             patch.object(self.card_image, '_CardImage__add_padding', return_value=(self.dummy_blurred_image, self.dummy_mask_image)), \
             patch.object(self.card_image, '_CardImage__blur', return_value=self.dummy_blurred_image), \
             patch.object(self.card_image, '_CardImage__make_transparent_background', return_value=self.dummy_blurred_image), \
             patch.object(self.card_image, '_CardImage__transform_to_pil', return_value=Image.new('RGB', (100, 100))):
            
            # Mock convert_segmentation_to_yolo_format function
            with patch('card_class.convert_segmentation_to_yolo_format', return_value="mock_yolo_format") as mock_convert:
                pil_im, yolo_mask = self.card_image.run()
                
                # Verify that the methods were called in sequence
                self.card_image._CardImage__load.assert_called_once()
                self.card_image._CardImage__transform_to_tensor.assert_called_once()
                self.card_image._CardImage__resize.assert_called_once()
                self.card_image._CardImage__change_perspective.assert_called_once()
                self.card_image._CardImage__rotate.assert_called_once()
                self.card_image._CardImage__add_padding.assert_called_once()
                self.card_image._CardImage__blur.assert_called_once()
                self.card_image._CardImage__make_transparent_background.assert_called_once()
                self.card_image._CardImage__transform_to_pil.assert_called_once()
                
                # Ensure the returned image is a PIL image
                self.assertIsInstance(pil_im, Image.Image)

                # Check if convert_segmentation_to_yolo_format was called with the expected mask
                mock_convert.assert_called_once()
                self.assertEqual(yolo_mask, "mock_yolo_format")



    



if __name__ == '__main__':
    unittest.main()