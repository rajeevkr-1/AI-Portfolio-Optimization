import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)

api_key = os.getenv("GOOGLE_API_KEY", "").strip()
assert api_key, "GOOGLE_API_KEY is missing or empty"

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)
print(model.invoke("how are you").content)