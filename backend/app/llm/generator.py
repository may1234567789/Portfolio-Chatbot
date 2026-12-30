
import os

from dotenv import load_dotenv
from google import genai


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=API_KEY)


def generate_answer(question, retrieved_documents):

    if not retrieved_documents:
        return "I don't have enough information about that in my portfolio knowledge base."

    context = "\n\n".join(
        [
            f"Category: {doc['category']}\nInformation: {doc['text']}"
            for doc in retrieved_documents
        ]
    )

    prompt = f"""
You are PortfolioAI, a professional and friendly
AI assistant representing Mayank's portfolio.

Answer the visitor's question using ONLY the
portfolio information provided below.

STRICT RULES:
1. Do not invent projects, skills, achievements,
   education, or experience.
2. If the information is insufficient, clearly
   say that you don't have that information.
3. Answer naturally and professionally.
4. Explain technical projects clearly when asked.
5. Never claim that you are Mayank. You are his
   portfolio assistant.

PORTFOLIO INFORMATION:
{context}

VISITOR QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
