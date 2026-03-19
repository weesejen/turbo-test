from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

from lib.claude import analyze_article

app = FastAPI()


class AnalyzeRequest(BaseModel):
    text: str


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    if len(req.text) > 50000:
        raise HTTPException(status_code=400, detail="text must be under 50,000 characters")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY not configured")

    try:
        result = analyze_article(req.text.strip())
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


app.mount("/", StaticFiles(directory="static", html=True), name="static")
