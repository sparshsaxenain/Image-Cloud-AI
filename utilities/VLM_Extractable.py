from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Literal, Dict, Any
from Directly_Extractable import ForbidModel

class OCRResult(ForbidModel):
    full_text: str
    languages: List[str] = Field(default_factory=list)

class FaceAttributes(ForbidModel):
    age_range: Optional[str] = None
    gender: Optional[Literal["female","male","unknown"]] = "unknown"
    emotion: Optional[str] = None
    glasses: Optional[bool] = None
    mask: Optional[bool] = None

class DetectedFaces(ForbidModel):
    person_id: Optional[List[str]] = None

class SafetyScores(ForbidModel):
    nudity: Optional[float] = Field(None, ge=0, le=1)
    violence: Optional[float] = Field(None, ge=0, le=1)
    self_harm: Optional[float] = Field(None, ge=0, le=1)
    hate_symbols: Optional[float] = Field(None, ge=0, le=1)
    medical: Optional[float] = Field(None, ge=0, le=1)
    overall: Optional[float] = Field(None, ge=0, le=1)

class ImageIndexText(ForbidModel):
    title: Optional[str] = None
    alt_text: Optional[str] = None
    caption: Optional[str] = None
    detailed_description: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)
    scene: Optional[str] = None
    style: List[str] = Field(default_factory=list)
    ocr: Optional[OCRResult] = None
    rag_text: Optional[str] = None
    query_expansion_terms: List[str] = Field(default_factory=list)