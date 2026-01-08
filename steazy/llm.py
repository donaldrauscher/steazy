import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from steazy.config import LLM_MODEL_NAME

load_dotenv()

_LLM = None

def get_llm():
    """Returns the raw LLM instance."""
    global _LLM
    if _LLM is not None:
        return _LLM

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables. Please set it in .env file.")
    
    _LLM = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, google_api_key=api_key)
    return _LLM


