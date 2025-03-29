from bing_image_downloader import downloader
from PIL import Image
import os
from tqdm import tqdm
from pathlib import Path

# List of background types you might want
background_queries = [
    "wood texture",
    "desk surface",
    "playing mat",
    "black table",
    "marble background",
    "carpet texture",
    "glass table texture",
    "rough paper texture"
]

output_dir = "backgrounds"
target_size = (1920, 1080)  # Resize to 1920x1080

if __name__ == "__main__":
    # Download images
    for query in background_queries:
        downloader.download(query, limit=50, output_dir=output_dir, adult_filter_off=True, force_replace=False, timeout=60)

    # Resize downloaded images
    for folder in tqdm(os.listdir(output_dir)):
        folder_path = os.path.join(output_dir, folder)
        if os.path.isdir(folder_path):
            for img_file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_file)
                try:
                    with Image.open(img_path) as img:
                        img = img.resize(target_size, Image.LANCZOS)
                        new_file = Path(img_path).with_suffix(".png")
                        img.save(img_path, format="png")  # Overwrite the existing image
                        Path(img_path).rename(new_file)
                except Exception as e:
                    print(f"Error resizing {folder_path}{img_file}: {e}")

    print("Download and resizing complete! Check the 'backgrounds' folder.")