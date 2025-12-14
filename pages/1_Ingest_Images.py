import streamlit as st
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Literal, Dict, Any

os.getenv("IMAGES_PATH")

