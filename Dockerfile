FROM python:3.13

# Set the working directory in the container
WORKDIR /

# Copy the requirements file into the container
COPY requirements.txt .

# Install the dependencies
# RUN sudo apt update
# RUN sudo dpkg --add-architecture i386
# RUN sudo apt-get update 
# RUN sudo apt-get install libgl1-mesa-glx:i386
# RUN sudo apt-get install -y libglib2.0-0
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy the rest of the application code into the container
COPY . .

# Expose the port that the app will run on
EXPOSE 3100

# Command to run the application using Uvicorn
CMD ["uvicorn", "fastapi_application:app", "--host", "0.0.0.0", "--port", "3100", "--workers", "1"]