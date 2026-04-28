import requests
import os

DATA_URL = "https://raw.githubusercontent.com/SachinthyaCodes/Email-Feedback-Classifier/main/data/feedback.csv"
DATA_PATH = "data/feedback.csv"

def download_data():
    if not os.path.exists("data"):
        os.makedirs("data")
    
    print(f"Downloading dataset from {DATA_URL}...")
    response = requests.get(DATA_URL)
    if response.status_code == 200:
        with open(DATA_PATH, "wb") as f:
            f.write(response.content)
        print("Download complete.")
    else:
        print(f"Failed to download data. Status code: {response.status_code}")

if __name__ == "__main__":
    download_data()
