
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="PortfolioAI API",
    description="AI-powered personal portfolio assistant",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Welcome to PortfolioAI API",
        "status": "running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }
