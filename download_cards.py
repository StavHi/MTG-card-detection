import requests
import os
import time


def get_bulk_data_info():
    """
    Get the bulk data metadata from Scryfall.
    We look for the data of type 'default_cards'.
    """
    bulk_url = "https://api.scryfall.com/bulk-data"
    print("Fetching bulk data info...")
    response = requests.get(bulk_url)
    response.raise_for_status()  # Raise an error if the request failed
    data = response.json()
    
    # Find the bulk data entry for 'default_cards'
    for entry in data['data']:
        if entry['type'] == 'default_cards':
            return entry
    raise ValueError("Bulk data for 'default_cards' not found.")

def download_bulk_cards_data(download_uri):
    """
    Download the bulk card data JSON from the provided download_uri.
    """
    print("Downloading bulk cards data (this may take a while)...")
    response = requests.get(download_uri)
    response.raise_for_status()
    return response.json()

def download_image(image_url, save_path):
    """
    Download a single image from image_url and save it to save_path.
    """
    try:
        img_response = requests.get(image_url)
        img_response.raise_for_status()
        with open(save_path, 'wb') as f:
            f.write(img_response.content)
        print(f"Downloaded: {save_path}")
    except Exception as e:
        print(f"Error downloading {image_url}: {e}")

def main():
    # Create directory to save card images
    output_dir = "card_images"
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Get the bulk data info for default_cards
    bulk_entry = get_bulk_data_info()
    download_uri = bulk_entry['download_uri']
    
    # Step 2: Download the bulk cards data JSON
    cards_data = download_bulk_cards_data(download_uri)
    
    # Step 3: Iterate through cards and download one image per card.
    # Note: Some cards have a simple 'image_uris' dict;
    # others (e.g. double-faced cards) use 'card_faces'.
    total_cards = len(cards_data)
    print(f"Found {total_cards} cards. Beginning download of images...")
    
    for index, card in enumerate(cards_data, start=1):
        image_url = None
        
        # If the card has a top-level image_uris entry, use it.
        if 'image_uris' in card:
            image_url = card['image_uris'].get('normal')
        # Otherwise, if the card has faces (e.g. double-faced cards), take the first face.
        elif 'card_faces' in card and isinstance(card['card_faces'], list):
            first_face = card['card_faces'][0]
            if 'image_uris' in first_face:
                image_url = first_face['image_uris'].get('normal')
        
        if image_url:
            # Build a safe filename using the card name and id
            card_name = card.get('name', 'unknown').replace('/', '_').replace('\\', '_')
            card_id = card.get('id', 'no-id')
            # Use the .jpg extension (Scryfall image URLs often end with .jpg)
            filename = f"{card_name}_{card_id}.png"
            save_path = os.path.join(output_dir, filename)
            
            # Download the image if it doesn't already exist
            if not os.path.exists(save_path):
                download_image(image_url, save_path)
            else:
                print(f"Already exists: {save_path}")
            
            # Optional: sleep briefly to be polite to the server
            time.sleep(0.1)
        else:
            print(f"No image found for card: {card.get('name', 'unknown')}")
        
        # Print progress every 100 cards
        if index % 100 == 0:
            print(f"Processed {index}/{total_cards} cards.")

if __name__ == "__main__":
    main()