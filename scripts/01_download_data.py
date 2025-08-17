import requests
import zipfile
import os

def download_and_unzip_data():
    """
    Downloads and unzips the dataset.
    """
    # URL of the dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"
    
    # Paths
    raw_data_path = "data/raw"
    zip_file_path = os.path.join(raw_data_path, "dataset_diabetes.zip")
    
    # Create the raw data directory if it doesn't exist
    os.makedirs(raw_data_path, exist_ok=True)
    
    # Download the file
    print("Downloading dataset...")
    response = requests.get(url)
    with open(zip_file_path, "wb") as f:
        f.write(response.content)
    print("Download complete.")
    
    # Unzip the file
    print("Unzipping dataset...")
    with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
        zip_ref.extractall(raw_data_path)
    print("Unzipping complete.")
    
    # Clean up the zip file
    os.remove(zip_file_path)
    print("Cleaned up zip file.")

if __name__ == "__main__":
    download_and_unzip_data()
