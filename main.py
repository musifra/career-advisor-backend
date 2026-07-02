from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from groq import Groq

app = FastAPI(title="Career Advisor Bot", description="AI-powered career guidance chatbot using Groq's free LLM API")

# Allow requests from any frontend (Vercel, localhost, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Groq client - reads API key from environment variable (set this on Render)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def home():
    return {"status": "Career Advisor Bot backend is running "}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.message or request.message.strip() == "":
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",   # free Groq model
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a friendly, knowledgeable Career Advisor Bot. "
                        "You help users with career guidance, resume tips, interview preparation, "
                        "choosing a career path, skill-building advice, and job search strategies. "
                        "Keep answers practical, encouraging, and easy to understand. "
                        "If asked something completely unrelated to careers, gently steer the "
                        "conversation back to career-related topics."
                    ),
                },
                {"role": "user", "content": request.message},
            ],
            temperature=0.7,
            max_tokens=500,
        )
        reply = completion.choices[0].message.content
        return ChatResponse(reply=reply)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")
