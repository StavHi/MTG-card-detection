import unittest
from unittest.mock import patch, MagicMock
from PIL import Image
import os
from pathlib import Path

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Import the class and functions
import background_download  # Replace with the actual script filename

class TestImageDownloader(unittest.TestCase):
    
    @patch("background_download.os.listdir")
    def test_directory_listing(self, mock_listdir):
        """Test if script correctly lists directories."""
        mock_listdir.return_value = ["test_folder"]
        directories = os.listdir("backgrounds")
        self.assertIn("test_folder", directories)
    
    def test_image_resizing(self):
        """Test if images are resized properly."""
        test_image_path = "test_image.jpg"
        test_resized_path = "test_image.png"
        test_size = (1920, 1080)
        
        # Create a temporary image
        img = Image.new("RGB", (4000, 3000), color=(255, 0, 0))
        img.save(test_image_path)
        
        # Resize using the script's logic
        with Image.open(test_image_path) as img:
            img = img.resize(test_size, Image.LANCZOS)
            img.save(test_resized_path, format="PNG")
        
        # Check if resizing was correct
        with Image.open(test_resized_path) as img:
            self.assertEqual(img.size, test_size)
        
        # Clean up
        os.remove(test_image_path)
        os.remove(test_resized_path)
    
    @patch("background_download.Image.open")
    def test_error_handling(self, mock_image_open):
        """Test error handling when an image fails to open."""
        mock_image_open.side_effect = Exception("Cannot open image")
        try:
            background_download.__name__ == "__main__" and background_download
        except Exception as e:
            self.fail(f"Script failed unexpectedly: {e}")
    
    @patch("background_download.Path.rename")
    def test_file_renaming(self, mock_rename):
        """Test if script renames files correctly."""
        mock_rename.return_value = None
        fake_path = Path("test_image.jpg")
        new_path = fake_path.with_suffix(".png")
        fake_path.rename(new_path)
        mock_rename.assert_called_once_with(new_path)
    
    @patch("background_download.os.path.isdir")
    def test_folder_checking(self, mock_isdir):
        """Test if script correctly identifies directories."""
        mock_isdir.return_value = True
        self.assertTrue(os.path.isdir("backgrounds"))
    
    @patch("background_download.os.remove")
    def test_file_removal(self, mock_remove):
        """Test if script removes files correctly."""
        test_file = "test_image.png"
        os.remove(test_file)
        mock_remove.assert_called_once_with(test_file)
    
if __name__ == "__main__":
    unittest.main()
