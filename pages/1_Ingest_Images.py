import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv
import time
from utilities.Directly_Extractable import extract_deterministic_metadata
from utilities.VLM_Extractable import vlm_extractable_image_description
load_dotenv()
input_images_folder_path = os.getenv("IMAGES_PATH")

st.set_page_config(
    page_title="Ingest Images", 
    page_icon="🖼️", 
    layout="wide"
)

st.title("Ingest Images")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic"}

def list_images(folder: str) -> list[str]:
    p = Path(folder)
    if not p.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    return sorted(
        str(f) for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )

def process_image(image_path: str):
    determistic_meta = extract_deterministic_metadata(image_path)
    vlm_meta = vlm_extractable_image_description(image_path)
    st.write(determistic_meta)
    st.write(vlm_meta)

if st.button("Process Images", width='stretch', type='primary'):
    total_images = list_images(input_images_folder_path)
    my_bar = st.progress(0, text=f"Processing 0 of {len(total_images)} images")
    for idx, img_path in enumerate(total_images):
        process_image(img_path)
        my_bar.progress((idx + 1) / len(total_images), text=f"Processing {idx + 1} of {len(total_images)} images")      
    st.success("Images processed successfully!")

images = list_images(input_images_folder_path)
cols = st.columns(4)
for idx, img_path in enumerate(images):
    with cols[idx % len(cols)]:
        st.image(img_path, width='stretch')