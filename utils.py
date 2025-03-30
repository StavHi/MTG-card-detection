from http.client import HTTPException
from pathlib import Path
from fastapi import UploadFile
from typing import Dict, List
import pandas as pd
import requests
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from io import BytesIO
import logging

from find_cards import predict

logger = logging.getLogger("DETECTION PROCESS")


def save_temp_file(file: UploadFile) -> Path:
    logger.info("Saving temporary file that was uploaded by the user.")
    try:
        contents = file.file.read()
        with open(file.filename, 'wb') as f:
            f.write(contents)
    except Exception:
        logger.error("Couldn't save image")
        raise HTTPException(status_code=500, detail='Something went wrong')
    finally:
        file.file.close()
    file_path = Path(file.filename)
    return file_path


def get_column_letter(col_num: int) -> str:
    """
    Converts column number to the matching string in excel file.
    """
    result = ''
    while col_num > 0:
        col_num, remainder = divmod(col_num - 1, 26)
        result = chr(65 + remainder) + result
    return result


def get_excel_bytes(wb: Workbook) -> BytesIO:
    output = BytesIO()
    wb.save(output)
    output.seek(0)
    return output


def create_excel_workbook(df: pd.DataFrame, 
                          columns_data: List[str],
                          add_imgs: bool,
                          img_size: int = 200):

    # Create an Excel Workbook and a Worksheet
    wb = Workbook()

    for sheet_name, curr_relevant_columns in \
        [("raw", df.columns), ("data", columns_data)]:
        curr_df = df[curr_relevant_columns]
        wb.create_sheet(sheet_name)
        ws = wb[sheet_name]

        # Set up the header row for the DataFrame's columns
        columns = list(curr_df.columns)
        for col_num, column_title in \
                enumerate(columns, 2 if add_imgs else 1):
            ws.cell(row=1, column=col_num, value=column_title)

        
        # Loop through the rows of the DataFrame, adding data and images
        for idx, row in curr_df.iterrows():
            if add_imgs:
                # Add image to the first column (A)
                image_url = row['image_uris']
                img = None
                try:
                    # Download the image
                    img_response = requests.get(image_url)
                    img = Image(BytesIO(img_response.content))

                    # Resize image as needed (e.g., 100x100)
                    img.width = img_size  # Adjust image width as needed
                    img.height = img_size  # Adjust image height as needed

                    # Insert the image into the corresponding cell in the first column
                    ws.add_image(img, f'A{idx + 2}')
                except Exception as e:
                    logger.error(f"Error loading image {image_url}: {e}")

            # Add data from the other columns
            for col_num, column in enumerate(columns, 
                                             2 if add_imgs else 1):
                ws.cell(row=idx + 2, column=col_num, value=str(row[column]))
            if add_imgs and img is not None:
                ws.row_dimensions[idx + 2].height = img.height

        # Adjust column widths to fit data
        for col_num, column_title in enumerate(columns, 1):
            max_length = 0
            column = get_column_letter(col_num)  # For column A, B, C, etc.

            # Find the maximum length of the content in the column
            for row in range(2, len(curr_df) + 2):
                cell_value = str(ws.cell(row=row, column=col_num).value)
                max_length = max(max_length, len(cell_value))

            # Set the column width based on the maximum length of content
            adjusted_width = (max_length + 2)
            ws.column_dimensions[column].width = max(img_size / 6, adjusted_width)

    if "Sheet" in wb:
        del wb["Sheet"]
    wb._sheets.sort(key=lambda ws: ws.title)
    return get_excel_bytes(wb)


def process_card(card: Dict):
    """
    Changing the card's data, so that a dataframe can be created.
    """
    if "multiverse_ids" in card:
        del card["multiverse_ids"]
    card["image_uris"] = card["image_uris"]["small"]
    for col in ["colors", "color_identity", "keywords", "games", "finishes",
                "artist_ids", "frame_effects"]:
        if col in card:
            card[col] = ", ".join(card[col])
    for col in ["legalities", "preview", "prices", "related_uris",
                "purchase_uris"]:
        if col in card:
            for k in card[col]:
                card[f"{col}_{k}"] = card[col][k]
            del card[col]
    return card


def post_process_data(cards_data: Dict,
                      columns_data: List[str],
                      add_imgs: bool):
    """
    Converts cards_data to an excel file.
    """
    logger.info("Creating excel file that contains"
                "information about detected cards.")
    cards_data_merged = [x[1] | {"predicted_name": x[0]} for x in cards_data
                         if x[1] is not None]
    cards_data_merged = [process_card(card) for card in cards_data_merged]
    df = pd.json_normalize(cards_data_merged)
    return create_excel_workbook(df, columns_data,
                                 add_imgs) 


if __name__ == "__main__":
    cards_data = predict(Path("34.png"))
