import os
from google import genai
from dotenv import load_dotenv

load_dotenv("/home/shw/pinocchio/.env")
api_key = os.getenv("GEMINI_API_KEY")

print(f"API Key starting with: {api_key[:10] if api_key else 'None'}")
client = genai.Client(api_key=api_key)

try:
    print("\nListing available models:")
    for m in client.models.list():
        print(f" - {m.name} (Supported: {m.supported_actions})")
except Exception as e:
    print(f"Error listing models: {e}")
