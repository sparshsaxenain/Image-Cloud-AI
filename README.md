# Image Cloud
Streamlit app for building an image index that can be searched with natural language. Images are ingested from a local folder, deterministic metadata is extracted (file info, EXIF, color stats), and a vision-language model generates searchable text (descriptions, keywords, captions). The UI is built with Streamlit and is organized into pages for ingestion and search.

## Features
- Ingest images from `IMAGES_PATH`, supported types: `.jpg`, `.jpeg`, `.png`, `.heic`.
- Deterministic metadata extraction: hashes, file/format/mime, width/height/aspect/orientation, EXIF (date, camera, GPS), and color statistics.
- VLM-powered semantic text via OpenAI-compatible API (see `utilities/VLM_Extractable.py`) to produce captions, keywords, entities, and other indexable text fields.
- Progress UI while processing; gallery preview of all images in the folder.
- Search page scaffolded (`pages/2_Search_Images.py`) for adding natural-language retrieval on the stored metadata.

## Project Structure
- `Homepage.py` — landing page for the Streamlit multi-page app.
- `pages/1_Ingest_Images.py` — UI to list and process images; calls deterministic and VLM extractors.
- `pages/2_Search_Images.py` — placeholder for natural-language search experience.
- `utilities/Directly_Extractable.py` — Pydantic schemas and deterministic metadata extractor (file info, EXIF, color stats).
- `utilities/VLM_Extractable.py` — VLM-backed semantic extraction using OpenAI-compatible API.
- `test-images/` — sample image folder (value used by default in `.env`).

## Setup
1. Python >= 3.10.
2. Install dependencies (no `requirements.txt` yet):
   ```bash
   pip install streamlit pillow pydantic python-dotenv openai
   ```
3. Configure environment in `.env` (example):
   ```env
   IMAGES_PATH="test-images"                 # folder to ingest
   VLM_MODEL="gemma3:27b"                    # model name sent to the API
   VLM_API_BASE_URL="https://your-base-url"  # OpenAI-compatible endpoint
   VLM_API_KEY="your-api-key"
   ```

## Run the App
```bash
streamlit run Homepage.py
```
- Use the sidebar to open **Ingest Images**.
- Click **Process Images** to iterate over files in `IMAGES_PATH`; deterministic metadata and VLM text are shown for each image.
- Thumbnails render in a 4-column grid for quick visual validation.

## How Extraction Works
- Deterministic extractor (`utilities/Directly_Extractable.py`):
  - Computes SHA-256/MD5, bytes, mime/format, dimensions, aspect, orientation.
  - Parses EXIF (date/time, camera info, GPS) into JSON-safe structures.
  - Derives top dominant colors plus brightness/contrast/saturation stats.
- VLM extractor (`utilities/VLM_Extractable.py`):
  - Encodes the image to Base64 and queries the configured OpenAI-compatible endpoint.
  - Parses the response into `ImageIndexText` (title, alt, caption, detailed description, keywords, entities, scene, style, OCR text, query expansion terms).
  - Returns a `VLMExtractableImage` object ready for indexing or storage.

## Next Steps
- Persist extracted metadata (e.g., SQLite, vector DB) instead of only displaying it.
- Implement natural-language search in `pages/2_Search_Images.py` that ranks images using the stored captions/keywords/entities plus deterministic signals.
