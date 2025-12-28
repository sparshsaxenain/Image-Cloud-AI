import base64
from pydantic import BaseModel, Field, ConfigDict, ValidationError
from typing import List, Optional, Literal, Dict, Any
from utilities.Directly_Extractable import ForbidModel
from PIL import Image, ExifTags
from dotenv import load_dotenv
import os
from openai import OpenAI
load_dotenv()

BASE_URL = f"{os.getenv('VLM_API_BASE_URL')}/v1"
API_KEY = os.getenv("VLM_API_KEY")

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)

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

class VLMExtractableImage(ForbidModel):
    image_index_text: Optional[ImageIndexText] = None
    detected_faces: Optional[DetectedFaces] = None
    face_attributes: Optional[FaceAttributes] = None
    safety_scores: Optional[SafetyScores] = None

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def _image_description(img_b64: str) -> ImageIndexText:
    response = client.responses.parse(
        model="gemma3:27b",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Describe this image and fill ALL fields in the schema."},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{img_b64}",
                    },
                ],
            }
        ],
        text_format=ImageIndexText,
    )

    parsed: Optional[ImageIndexText] = getattr(response, "output_parsed", None)
    if parsed is None:
        try:
            return ImageIndexText.model_validate_json(response.output_text)
        except Exception as e:
            raise RuntimeError(
                "Model did not return a parsable ImageIndexText. "
                f"Raw output_text (first 500 chars): {response.output_text[:500]!r}"
            ) from e

    return parsed

def vlm_extractable_image_description(image_path: str) -> VLMExtractableImage:
    base64_image = encode_image(image_path)
    image_index_text = _image_description(base64_image)

    return VLMExtractableImage(
        image_index_text=image_index_text,
        detected_faces=None,
        face_attributes=None,
        safety_scores=None,
    )