from pydantic import BaseModel
from typing import Literal

class TranscriptionResult(BaseModel):
    text: str
    language_code: str
    duration_ms: float

class Chunk(BaseModel):
    id: str
    text: str
    source: str
    strategy: Literal["fixed", "recursive", "semantic"]

