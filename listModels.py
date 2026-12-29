import os, json, urllib.request
from dotenv import load_dotenv

load_dotenv()

url = (
    "https://generativelanguage.googleapis.com/v1beta/models"
    f"?key={os.getenv('GOOGLE_API_KEY')}&pageSize=100"
)
data = json.load(urllib.request.urlopen(url))

for m in data["models"]:
    name = m["name"].replace("models/", "")
    if "flash" in name and not any(x in name for x in ["image", "tts", "live", "embedding", "audio"]):
        print(name)