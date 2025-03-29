
import json
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional
import logging

import requests

logger = logging.getLogger("SCRYFALL QUERY")

DB_PATH = Path("scryfall.db")
API_SCRYFALL = "https://api.scryfall.com/cards"


def create_db():
    if not DB_PATH.exists():
        # Connect to SQLite (creates 'cards.db' if it doesn’t exist)
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        # Create a table with a name column
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cards (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            scryfall_data JSON
        )
        """)

        # Used to check if this name was already queried.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS queries_cards (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        )
        """)

        # Create an index on the 'name' column
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_name ON cards(name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_name ON "
                       "queries_cards(name)")


def query_db_by_card_name(card_name: str) -> Optional[List[str]]:
    """
    Given a card name, queries the DB, if the card name exists, returns
    a list of the image urls.
    """
    res = None
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
                   SELECT name
                   FROM queries_cards
                   WHERE name = ?
                   """, (card_name, ))
    result = cursor.fetchall()
    if len(result) > 0:
        cursor.execute("""
                    SELECT json_extract(value, '$.image_uris.normal')
                    FROM cards, json_each(cards.scryfall_data)
                    WHERE name = ?
                    """, (card_name, ))
        result = cursor.fetchall()
        res = [row[0] for row in result]
    return res


def query_db_by_card_name_and_idx(card_name: str,
                                  card_idx: int) -> Optional[Dict]:
    """
    Given a card name, queries the DB, if the card name exists, returns
    a list of the image urls.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(f"""
                   SELECT
                   json_extract(scryfall_data,
                    '$[{card_idx}]')
                   FROM cards
                   WHERE name = ?
                   """, (card_name, ))
    result = cursor.fetchall()
    res = None
    if len(result) > 0 and result[0][0] is not None:
        res = json.loads(result[0][0])
    return res


def add_data_to_db(card_name: str, scryfall_data: Dict,
                   min_size: int = 500):
    scryfall_data = scryfall_data["data"]
    scryfall_data = [data for data in scryfall_data if "image_uris" in data]
    scryfall_data = scryfall_data[:min(min_size, len(scryfall_data))]
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO cards (name, scryfall_data) VALUES (?, ?)",
                   (card_name, json.dumps(scryfall_data),))
    cursor.execute("INSERT INTO queries_cards (name) VALUES (?)",
                   (card_name,))
    conn.commit()


def query_scryfall(card_name: str) -> List[str]:
    """
    Given a card name, queries the DB, or Scryfall API.
    If the card name exists, returns a list of the image urls.
    """
    create_db()
    scryfall_cards_img_urls = query_db_by_card_name(card_name)
    if scryfall_cards_img_urls is None:
        logger.info(f"{card_name} not found in DB, querying from Scryfall")
        api_link = f"{API_SCRYFALL}/search?q={card_name}&unique=prints&" + \
            "include_multilingual=true"
        scryfall_cards_data = requests.get(api_link)
        if scryfall_cards_data.ok:
            scryfall_cards_data = scryfall_cards_data.text
            add_data_to_db(card_name, json.loads(scryfall_cards_data))
            logger.info("Saved query to DB")
            scryfall_cards_img_urls = query_db_by_card_name(card_name)
        else:
            scryfall_cards_img_urls = []
    return scryfall_cards_img_urls
