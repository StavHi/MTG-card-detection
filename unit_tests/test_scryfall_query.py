import unittest
from unittest.mock import patch, MagicMock
import json
import sqlite3
import os

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scryfall_query import (
    create_db, query_db_by_card_name, query_db_by_card_name_and_idx,
    add_data_to_db, query_scryfall, DB_PATH, API_SCRYFALL
)
import requests


class TestScryfallQueries(unittest.TestCase):


    @patch("sqlite3.connect")
    def test_query_db_by_card_name_found(self, mock_connect):
        """ Test querying the database by card name when the card is found """
        
        # Mock database connection and cursor
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        # Mock the query response for card name 'Black Lotus'
        mock_cursor.fetchall.return_value = [('Black Lotus',)]
        mock_cursor.execute.return_value = [('https://image.url',)]

        # Test query_db_by_card_name
        result = query_db_by_card_name("Black Lotus")
        
        self.assertEqual(result, ["Black Lotus"])

    @patch("sqlite3.connect")
    def test_query_db_by_card_name_not_found(self, mock_connect):
        """ Test querying the database by card name when the card is not found """

        # Mock database connection and cursor
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        # Test query_db_by_card_name
        mock_cursor.fetchall.return_value = []
        result = query_db_by_card_name("Black Lotus")
        
        self.assertEqual(result, None)

    @patch("sqlite3.connect")
    def test_add_data_to_db(self, mock_connect):
        """ Test adding data to the database """

        # Mock database connection and cursor
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        scryfall_data = {
            "data": [
                {
                    "name": "Black Lotus",
                    "image_uris": {"normal": "https://image.url"}
                }
            ]
        }

        # Test add_data_to_db
        add_data_to_db("Black Lotus", scryfall_data)

        # Assert that the SQL insert commands were executed
        mock_cursor.execute.assert_any_call("INSERT INTO cards (name, scryfall_data) VALUES (?, ?)",
                                            ("Black Lotus", json.dumps(scryfall_data["data"])))
        mock_cursor.execute.assert_any_call("INSERT INTO queries_cards (name) VALUES (?)", ("Black Lotus",))


if __name__ == "__main__":
    unittest.main()