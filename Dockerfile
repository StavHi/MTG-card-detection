FROM python:3.13

# Set the build argument (API_KEY)
ARG GEMINI_API_KEY

# Set the working directory in the container
WORKDIR /


# Set the environment variable inside the container
ENV GEMINI_API_KEY=${GEMINI_API_KEY}


# Copy the requirements file into the container
COPY requirements.txt .

# Install the dependencies
# RUN sudo apt update
# RUN sudo dpkg --add-architecture i386
# RUN sudo apt-get update 
# RUN sudo apt-get install libgl1-mesa-glx:i386
# RUN sudo apt-get install -y libglib2.0-0
RUN apt update
# Dependency for opencv-python (cv2). `import cv2` raises ImportError: libGL.so.1: cannot open shared object file: No such file or directory
# Solution from https://askubuntu.com/a/1015744
RUN apt install -y libgl1-mesa-glx
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy the rest of the application code into the container
COPY *.py .
COPY mtg_cards_detect_weights.pt .

# Expose the port that the app will run on
EXPOSE 3100

# Command to run the application using Uvicorn
CMD ["uvicorn", "fastapi_application:app", "--host", "0.0.0.0", "--port", "3100", "--workers", "1", "--timeout-keep-alive", "20"]