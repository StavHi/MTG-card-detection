

# MTG Card detection 

This projects aims to detect MTG (Magic the gathering) cards and output an excel file that contains all the detected cards information.
I'm using an already trained YOLO model to detect the cards, then use Gemini API to find its name (YOLO model can't classify thousands of object)
Using Scryfall I get all the cards with this name (they have different art), and then use Gemini API to find the best matching card in all the 
cards from Scryfall.

Before querying from Scryfall, I check if there was a query previouslt in a database, if there was I return the relevant data (images for the next
usage of Gemini). If there is no result, I query the Scryfall API and save it on database to prevent querying again.

I use these results to create an excel file that contains image and all their information.

I also created a site using ChatGPT to make the API call to the Azure server easier.

Please note that the API call for querying a single video might take a long time, that is because my Azure server has limited resources (no GPU for example).

## Installation

Before running locally on your computer, you should run the following code:

```bash
pip install requirements.txt
```

## Installation - Model training
Please follow the following steps if you want to train the YOLO model on the MTG cards dataset:

Run:
```bash
pip install imgaug@git+https://github.com/StavHi/imgaug@d1ce757e347bc918413e16232338aa8d753a1bcd
```

To make the dataset locally:
```bash
python background_download.py
python download_cards.py
python dataset_creation.py
```

To run the model:
```bash
python train_model.py
```

## Run Image Detection:

To run the image detection locally, you can run the file find_cards.py
Please remember to change the file name before.

On server, use the following API call:

https://mtg-card-detection-cgdke4hefhd6hmgv.canadacentral-01.azurewebsites.net/get-cards-in-image

And upload an image file with the key of image_file


## Run Video Detection:

To run the video detection locally, you can run the file video_detection.py
Please remember to change the file name before.

On server, use the following API call:

https://mtg-card-detection-cgdke4hefhd6hmgv.canadacentral-01.azurewebsites.net/predict-video

And upload a video file with the key of video_file


## Run the site locally:
To run the site locally, please run the following in the main directory:

```bash
python -m http.server 5500
```

Then enter http://localhost:5500/site.html


## Run server locally:
To run the server locally, please run the "fastapi_application.py" file
And change the variable "islocal" to true in "site.html" file.