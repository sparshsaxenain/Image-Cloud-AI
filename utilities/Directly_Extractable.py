from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Literal, Dict, Any
from __future__ import annotations
import hashlib
import mimetypes
from pathlib import Path
from collections import Counter
import colorsys
import math
import statistics
from typing import Any, Dict, Optional, Tuple
from PIL import Image, ExifTags

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".tiff", ".tif", ".bmp", ".heic", ".avif"}

DATE_DDMMYYYY_REGEX = r"^(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-\d{4}$"
TIME_24H_REGEX = r"^([01][0-9]|2[0-3]):[0-5][0-9](:[0-5][0-9])?$"

class ForbidModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ImageSource(ForbidModel):
    uri: str
    source_type: Literal["upload", "url", "s3", "gcs", "azure_blob", "filesystem", "camera"]
    collected_at: str = Field(..., pattern=DATE_DDMMYYYY_REGEX)
    collected_time: Optional[str] = Field(None, pattern=TIME_24H_REGEX)

class FileInfo(ForbidModel):
    filename: Optional[str] = None
    mime_type: Optional[str] = None
    format: Optional[Literal["jpeg","jpg","png","webp","gif","tiff","bmp","heic","avif","svg","unknown"]] = "unknown"
    bytes: Optional[int] = Field(None, ge=0)
    sha256: Optional[str] = None
    md5: Optional[str] = None

class Dimensions(ForbidModel):
    width_px: int = Field(..., ge=1)
    height_px: int = Field(..., ge=1)
    aspect_ratio: Optional[float] = Field(None, gt=0)
    orientation: Optional[Literal["landscape","portrait","square","unknown"]] = "unknown"

class GeoPoint(ForbidModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    altitude_m: Optional[float] = None
    accuracy_m: Optional[float] = Field(None, ge=0)
    place_name: Optional[str] = None
    country: Optional[str] = None
    region: Optional[str] = None
    city: Optional[str] = None

class CameraInfo(ForbidModel):
    make: Optional[str] = None
    model: Optional[str] = None
    lens: Optional[str] = None
    software: Optional[str] = None

class CaptureInfo(ForbidModel):
    date_taken: Optional[str] = Field(None, pattern=DATE_DDMMYYYY_REGEX)
    time_taken: Optional[str] = Field(None, pattern=TIME_24H_REGEX)
    timezone: Optional[str] = None
    gps: Optional[GeoPoint] = None
    camera: Optional[CameraInfo] = None
    exif: Optional[Dict[str, Any]] = None

class DominantColor(ForbidModel):
    hex: str = Field(..., pattern=r"^#[0-9a-fA-F]{6}$")
    percent: Optional[float] = Field(None, ge=0, le=100)

class ColorProfile(ForbidModel):
    dominant_colors: List[DominantColor] = Field(default_factory=list)
    avg_brightness: Optional[float] = Field(None, ge=0, le=1)
    contrast: Optional[float] = Field(None, ge=0)
    saturation: Optional[float] = Field(None, ge=0, le=1)

class DirectlyExtractableMetadata(ForbidModel):
    file: FileInfo
    dimensions: Dimensions
    capture: Optional[CaptureInfo] = None
    color: ColorProfile

DATE_DDMMYYYY = "%d-%m-%Y"

# ---------- helpers ----------
def _hash_file(path: Path, algo: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _orientation_from_dims(w: int, h: int) -> str:
    if w == h:
        return "square"
    return "landscape" if w > h else "portrait"


def _safe_json_value(v: Any) -> Any:
    """
    Convert Pillow EXIF types (IFDRational, bytes, tuples) to JSON-safe values.
    """
    # bytes -> hex (or you can base64)
    if isinstance(v, (bytes, bytearray)):
        return v.hex()

    # Pillow rationals often behave like numbers; try float
    try:
        # Avoid turning strings into float
        if isinstance(v, str):
            return v
        if hasattr(v, "numerator") and hasattr(v, "denominator"):
            return float(v)
    except Exception:
        pass

    # tuples/lists/dicts recursively
    if isinstance(v, (list, tuple)):
        return [_safe_json_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe_json_value(val) for k, val in v.items()}

    # basic types
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v

    # fallback: string repr
    return str(v)


def _parse_exif_datetime(dt: str) -> Tuple[Optional[str], Optional[str]]:
    """
    EXIF DateTimeOriginal format is typically: 'YYYY:MM:DD HH:MM:SS'
    Return (DD-MM-YYYY, HH:MM:SS) or (None, None) if parse fails.
    """
    if not dt or not isinstance(dt, str):
        return None, None

    dt = dt.strip()
    # common patterns:
    # 2025:12:13 16:18:22
    # 2025:12:13 16:18:22+05:30 (rare)
    # We'll split on space first.
    parts = dt.split()
    if len(parts) < 2:
        return None, None

    date_part, time_part = parts[0], parts[1]
    # strip any timezone suffix on time like 16:18:22+05:30
    time_part = time_part.split("+")[0].split("-")[0]

    try:
        y, m, d = date_part.split(":")
        ddmmyyyy = f"{d.zfill(2)}-{m.zfill(2)}-{y}"
        # keep HH:MM or HH:MM:SS
        t = time_part
        if len(t.split(":")) == 2:
            t = t + ":00"
        return ddmmyyyy, t
    except Exception:
        return None, None


def _dms_to_decimal(dms: Any, ref: Optional[str]) -> Optional[float]:
    """
    dms is usually a tuple of 3 rationals: (deg, min, sec)
    ref is 'N'/'S' or 'E'/'W'
    """
    if not dms or not isinstance(dms, (list, tuple)) or len(dms) < 3:
        return None

    def as_float(x: Any) -> float:
        if hasattr(x, "numerator") and hasattr(x, "denominator"):
            return float(x)
        return float(x)

    try:
        deg = as_float(dms[0])
        minute = as_float(dms[1])
        sec = as_float(dms[2])
        val = deg + (minute / 60.0) + (sec / 3600.0)
        if ref in ("S", "W"):
            val = -val
        return val
    except Exception:
        return None


def _extract_color_stats(img: Image.Image, top_k: int = 5) -> Dict[str, Any]:
    """
    Deterministic pixel statistics. Not semantic.
    """
    rgb = img.convert("RGB")
    # Downsample for speed; still deterministic.
    small = rgb.copy()
    small.thumbnail((256, 256))

    pixels = list(small.getdata())
    if not pixels:
        return {"dominant_colors": [], "avg_brightness": None, "contrast": None, "saturation": None}

    counts = Counter(pixels)
    total = sum(counts.values())
    most_common = counts.most_common(top_k)

    dominant = []
    for (r, g, b), c in most_common:
        dominant.append(
            {"hex": f"#{r:02X}{g:02X}{b:02X}", "percent": round((c / total) * 100.0, 2)}
        )

    # luminance, contrast, saturation in [0..1] ranges
    lums = []
    sats = []
    for r, g, b in pixels:
        # relative luminance (sRGB)
        lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
        lums.append(lum)
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        sats.append(s)

    avg_brightness = float(sum(lums) / len(lums))
    contrast = float(statistics.pstdev(lums)) if len(lums) > 1 else 0.0
    saturation = float(sum(sats) / len(sats))

    return {
        "dominant_colors": dominant,
        "avg_brightness": round(avg_brightness, 4),
        "contrast": round(contrast, 4),
        "saturation": round(saturation, 4),
    }


def _get_exif(img: Image.Image) -> Dict[str, Any]:
    """
    Returns a dict with human-readable EXIF tag names.
    """
    exif_out: Dict[str, Any] = {}
    raw = img.getexif()
    if not raw:
        return exif_out

    for tag_id, value in raw.items():
        tag = ExifTags.TAGS.get(tag_id, str(tag_id))
        exif_out[tag] = _safe_json_value(value)

    # GPS is stored in a sub-IFD
    gps_ifd = raw.get(34853)  # GPSInfo
    if gps_ifd:
        gps_parsed = {}
        try:
            for gps_tag_id, gps_val in gps_ifd.items():
                gps_tag = ExifTags.GPSTAGS.get(gps_tag_id, str(gps_tag_id))
                gps_parsed[gps_tag] = _safe_json_value(gps_val)
            exif_out["GPSInfo"] = gps_parsed
        except Exception:
            pass

    return exif_out


# ---------- main extraction ----------
def extract_deterministic_metadata(image_path: str | Path) -> DirectlyExtractableMetadata:
    p = Path(image_path)

    # file info from bytes / storage
    file_bytes = p.stat().st_size
    sha256 = _hash_file(p, "sha256")
    md5 = _hash_file(p, "md5")

    # open with Pillow
    capture_info: Optional[CaptureInfo] = None
    with Image.open(p) as img:
        width, height = img.size
        aspect_ratio = width / height if height else None
        orientation = _orientation_from_dims(width, height)

        # format/mime
        fmt = (img.format or "").lower() or "unknown"
        # Pillow has Image.MIME mapping for many formats
        mime_type = Image.MIME.get(img.format, None) if img.format else None
        if not mime_type:
            # fallback guess
            mime_type, _ = mimetypes.guess_type(str(p))

        # EXIF
        exif = _get_exif(img)

        # capture (from EXIF if present)
        capture: Optional[Dict[str, Any]] = None
        date_taken: Optional[str] = None
        time_taken: Optional[str] = None
        tz: Optional[str] = None
        if exif:
            # best-effort datetime
            dt = exif.get("DateTimeOriginal") or exif.get("DateTimeDigitized") or exif.get("DateTime")
            date_taken, time_taken = _parse_exif_datetime(dt) if isinstance(dt, str) else (None, None)

            # timezone offsets (EXIF 2.31+)
            tz = exif.get("OffsetTimeOriginal") or exif.get("OffsetTimeDigitized") or exif.get("OffsetTime")

            # camera fields
            make = exif.get("Make")
            model = exif.get("Model")
            software = exif.get("Software")
            lens = exif.get("LensModel") or exif.get("LensMake")  # LensMake is a weak fallback

            # gps fields
            gps_block = None
            gps_info = exif.get("GPSInfo")
            if isinstance(gps_info, dict):
                lat = _dms_to_decimal(gps_info.get("GPSLatitude"), gps_info.get("GPSLatitudeRef"))
                lon = _dms_to_decimal(gps_info.get("GPSLongitude"), gps_info.get("GPSLongitudeRef"))

                alt = gps_info.get("GPSAltitude")
                alt_ref = gps_info.get("GPSAltitudeRef")
                try:
                    alt_val = float(alt) if alt is not None else None
                    # 1 means below sea level in EXIF spec
                    if alt_val is not None and alt_ref in (1, "1"):
                        alt_val = -alt_val
                except Exception:
                    alt_val = None

                # accuracy proxy: GPSDOP (Dilution of Precision) sometimes present
                acc = gps_info.get("GPSDOP")
                try:
                    acc_val = float(acc) if acc is not None else None
                except Exception:
                    acc_val = None

                if lat is not None and lon is not None:
                    gps_block = {
                        "latitude": round(lat, 7),
                        "longitude": round(lon, 7),
                        "altitude_m": alt_val,
                        "accuracy_m": acc_val,
                        # place_name/city/region/country require reverse-geocoding (NOT deterministic from image)
                        "place_name": None,
                        "country": None,
                        "region": None,
                        "city": None,
                    }

            capture = {
                "date_taken": date_taken,
                "time_taken": time_taken,
                "timezone": tz if isinstance(tz, str) else None,
                "gps": gps_block,
                "camera": {
                    "make": make if isinstance(make, str) else None,
                    "model": model if isinstance(model, str) else None,
                    "lens": lens if isinstance(lens, str) else None,
                    "software": software if isinstance(software, str) else None,
                },
                "exif": exif,  # already JSON-safe
            }

        # color stats (deterministic)
        color_stats = _extract_color_stats(img, top_k=5)

        # hydrate capture into model instances
        tz_value = tz if isinstance(tz, str) else None

        gps_point = None
        if capture and capture.get("gps"):
            gps_data = capture["gps"]
            gps_point = GeoPoint(
                latitude=gps_data["latitude"],
                longitude=gps_data["longitude"],
                altitude_m=gps_data.get("altitude_m"),
                accuracy_m=gps_data.get("accuracy_m"),
            )

        camera_info = None
        if capture and capture.get("camera"):
            camera_data = capture["camera"]
            if any(camera_data.values()):
                camera_info = CameraInfo(**camera_data)

        exif_data = exif or None
        if any([date_taken, time_taken, tz_value, gps_point, camera_info, exif_data]):
            capture_info = CaptureInfo(
                date_taken=date_taken,
                time_taken=time_taken,
                timezone=tz_value,
                gps=gps_point,
                camera=camera_info,
                exif=exif_data,
            )

    file_info = FileInfo(
        filename=p.name,
        mime_type=mime_type,
        format=fmt,
        bytes=file_bytes,
        sha256=sha256,
        md5=md5,
    )

    dimensions = Dimensions(
        width_px=width,
        height_px=height,
        aspect_ratio=round(aspect_ratio, 6) if aspect_ratio else None,
        orientation=orientation,
    )

    dominant_colors = [
        DominantColor(hex=c["hex"], percent=c.get("percent"))
        for c in color_stats["dominant_colors"]
    ]
    color_profile = ColorProfile(
        dominant_colors=dominant_colors,
        avg_brightness=color_stats.get("avg_brightness"),
        contrast=color_stats.get("contrast"),
        saturation=color_stats.get("saturation"),
    )

    return DirectlyExtractableMetadata(
        file=file_info,
        dimensions=dimensions,
        capture=capture_info,
        color=color_profile,
    )
