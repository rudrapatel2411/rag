from fastapi import FastAPI, UploadFile, File
import shutil
import os
from app.config import settings
from app.schemas import TranscriptionResult
from app.stt import transcribe

app = FastAPI(title="Voice-Enabled RAG API")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/transcribe", response_model=TranscriptionResult)
def transcribe_audio(file: UploadFile = File(...)):
    temp_file_path = f"temp_{file.filename}"
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        result = transcribe(temp_file_path)
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            
    return result
