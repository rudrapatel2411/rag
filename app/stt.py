import time
import requests
from tenacity import retry, stop_after_attempt, wait_exponential
from app.config import settings
from app.schemas import TranscriptionResult

# Note: Sarvam REST endpoint is synchronous and best for <=30s clips.
# For longer audio, batch API is the recommended upgrade path.

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def transcribe(audio_path: str) -> TranscriptionResult:
    start_time = time.time()
    
    url = "https://api.sarvam.ai/speech-to-text"
    headers = {
        "api-subscription-key": settings.sarvam_api_key
    }
    
    # Using saaras:v3 and mode="transcribe"
    data = {
        "model": "saaras:v3",
        "mode": "transcribe",
        "language_code": "unknown"
    }
    
    with open(audio_path, "rb") as f:
        files = {"file": f}
        response = requests.post(url, headers=headers, data=data, files=files)
        response.raise_for_status()
        
    result_json = response.json()
    duration_ms = (time.time() - start_time) * 1000
    
    return TranscriptionResult(
        text=result_json.get("transcript", ""),
        language_code=result_json.get("language_code", "unknown"),
        duration_ms=duration_ms
    )
