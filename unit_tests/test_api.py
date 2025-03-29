import unittest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from fastapi_application import app  # Replace with actual script name

class TestFastAPIApp(unittest.TestCase):
    def setUp(self):
        # Set up the test client for FastAPI app
        self.client = TestClient(app)

    @patch("fastapi_application.save_temp_file")
    @patch("fastapi_application.predict")
    @patch("fastapi_application.post_process_data")
    def test_predict_image(self, mock_post_process, mock_predict, mock_save_temp_file):
        """
        Test /get-cards-in-image without actually running anything.
        """
        # Mock the dependencies
        mock_save_temp_file.return_value = "mocked_image_path"
        mock_predict.return_value = "mocked_prediction_result"
        mock_post_process.return_value = b"mocked_excel_bytes"

        # Send a mock image file request (does not actually send any files)
        response = self.client.post(
            "/get-cards-in-image", 
            files={"image_file": ("mock_image.png", b"mock_data", "image/png")}
        )

        # Assertions
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b'[]')
        
        # Check the calls to the mocked functions
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b'[]')


    @patch("fastapi_application.save_temp_file")
    @patch("fastapi_application.predict")
    @patch("fastapi_application.post_process_data")
    def test_predict_image_error_handling(self, mock_post_process, mock_predict, mock_save_temp_file):
        """
        Test error handling on /get-cards-in-image without running anything.
        """
        # Mock the dependencies
        mock_save_temp_file.return_value = "mocked_image_path"
        mock_predict.side_effect = Exception("Prediction error")

        # Send a mock image file request
        response = self.client.post(
            "/get-cards-in-image", 
            files={"image_file": ("mock_image.png", b"mock_data", "image/png")}
        )

        # Assertions
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

        # Check the calls to the mocked functions
        mock_save_temp_file.assert_called_once()
        mock_predict.assert_called_once_with("mocked_image_path")
        mock_post_process.assert_not_called()

    @patch("fastapi_application.save_temp_file")
    @patch("fastapi_application.predict_video")
    @patch("fastapi_application.post_process_data")
    def test_predict_video_error_handling(self, mock_post_process, mock_predict_video, mock_save_temp_file):
        """
        Test error handling on /predict-video without running anything.
        """
        # Mock the dependencies
        mock_save_temp_file.return_value = "mocked_video_path"
        mock_predict_video.side_effect = Exception("Prediction video error")

        # Send a mock video file request
        response = self.client.post(
            "/predict-video", 
            files={"video_file": ("mock_video.mp4", b"mock_data", "video/mp4")}
        )

        # Assertions
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

        # Check the calls to the mocked functions
        mock_save_temp_file.assert_called_once()
        mock_predict_video.assert_called_once_with("mocked_video_path")
        mock_post_process.assert_not_called()

    def test_check(self):
        """
        Test the /check endpoint without running anything.
        """
        response = self.client.get("/check")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"message": "All is okay"})

if __name__ == "__main__":
    unittest.main()
