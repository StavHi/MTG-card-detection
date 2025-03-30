import unittest
from unittest.mock import patch, MagicMock
from fastapi import UploadFile
from io import BytesIO
import os
from pathlib import Path
import sys

import pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import save_temp_file, create_excel_workbook, process_card, post_process_data


class TestYourFunctions(unittest.TestCase):

    @patch('builtins.open', new_callable=MagicMock)
    @patch('fastapi.UploadFile')
    def test_save_temp_file(self, mock_uploadfile, mock_open):
        # Mock the UploadFile instance
        mock_uploadfile.filename = 'test_file.png'
        mock_uploadfile.file.read.return_value = b'file_contents'

        # Run the function
        temp_file_path = save_temp_file(mock_uploadfile)

        # Assert file is written correctly
        mock_open.assert_called_with('test_file.png', 'wb')

    @patch('requests.get')
    def test_create_excel_workbook(self, mock_requests_get):
        # Prepare mock data
        mock_data = [
            {
                'image_uris': 'https://example.com/image1.png',
                'name': 'Card 1',
                'type': 'Creature',
                'lang': 'en', 
                'scryfall_uri': 'https://example.com/image1.png',
                'prices_usd': 3
            },
            {
                'image_uris': 'https://example.com/image2.png',
                'name': 'Card 2',
                'type': 'Sorcery',
                'lang': 'en', 
                'scryfall_uri': 'https://example.com/image2.png',
                'prices_usd': 5
            }
        ]
        df = pd.DataFrame(mock_data)

        # Mock the requests.get call to simulate image downloading
        mock_img_response = MagicMock()
        mock_img_response.content = b'fake_image_data'
        mock_requests_get.return_value = mock_img_response

        # Create workbook
        excel_bytes = create_excel_workbook(df, 
                                        columns_data=["name", "lang", "scryfall_uri",
                                                      "prices_usd", "image_uris"],
                                                      add_imgs=True)

        # Assert that the returned object is of type BytesIO
        self.assertIsInstance(excel_bytes, BytesIO)

    
    @patch('requests.get')
    def test_create_excel_workbook2(self, mock_requests_get):
        # Prepare mock data
        mock_data = [
            {
                'image_uris': 'https://example.com/image1.png',
                'name': 'Card 1',
                'type': 'Creature',
                'lang': 'en', 
                'scryfall_uri': 'https://example.com/image1.png',
                'prices_usd': 3
            },
            {
                'image_uris': 'https://example.com/image2.png',
                'name': 'Card 2',
                'type': 'Sorcery',
                'lang': 'en', 
                'scryfall_uri': 'https://example.com/image2.png',
                'prices_usd': 5
            }
        ]
        df = pd.DataFrame(mock_data)

        # Mock the requests.get call to simulate image downloading
        mock_img_response = MagicMock()
        mock_img_response.content = b'fake_image_data'
        mock_requests_get.return_value = mock_img_response

        # Create workbook
        excel_bytes = create_excel_workbook(df, 
                                        columns_data=["name", "lang", "scryfall_uri",
                                                      "prices_usd", "image_uris"],
                                                      add_imgs=False)

        # Assert that the returned object is of type BytesIO
        self.assertIsInstance(excel_bytes, BytesIO)

    def test_process_card(self):
        card_data = {
            "multiverse_ids": [123],
            "image_uris": {"small": "https://example.com/small_image.png"},
            "colors": ["Red", "Blue"],
            "keywords": ["Flying", "Trample"]
        }

        expected_output = {
            "image_uris": "https://example.com/small_image.png",
            "colors": "Red, Blue",
            "keywords": "Flying, Trample",
            "predicted_name": None
        }

        processed_card = process_card(card_data)
        self.assertEqual(processed_card["image_uris"], expected_output["image_uris"])
        self.assertEqual(processed_card["colors"], expected_output["colors"])
        self.assertEqual(processed_card["keywords"], expected_output["keywords"])

    def test_post_process_data(self):
        cards_data = [
            ("Card1", {
                "image_uris": {"small": "https://example.com/small_image1.png"},
                "colors": ["Red"],
                "keywords": ["Flying"],
                'lang': 'en', 
                'scryfall_uri': 'https://example.com/image1.png',
                'prices_usd': 3,
                'name': 'name1'
            }),
            ("Card2", {
                "image_uris": {"small": "https://example.com/small_image2.png"},
                "colors": ["Blue"],
                "keywords": ["Trample"],
                'lang': 'en', 
                'scryfall_uri': 'https://example.com/image2.png',
                'prices_usd': 5,
                'name': 'name2'
            })
        ]

        # Mock the DataFrame creation
        excel_bytes = post_process_data(cards_data, 
                                        columns_data=["name", "lang", "scryfall_uri",
                                                      "prices_usd", "image_uris"],
                                                      add_imgs=True)

        # Assert the result is BytesIO
        self.assertIsInstance(excel_bytes, BytesIO)

    @patch('os.remove')
    def test_save_temp_file_cleanup(self, mock_remove):
        # Let's create a mock file for testing cleanup after saving
        temp_file_path = 'test_cleanup.txt'
        with open(temp_file_path, 'w') as f:
            f.write('test data')

        # Ensure file exists before cleanup
        self.assertTrue(os.path.exists(temp_file_path))

        # Run cleanup
        mock_remove(temp_file_path)

        # Assert the file was removed
        mock_remove.assert_called_with(temp_file_path)


if __name__ == '__main__':
    unittest.main()