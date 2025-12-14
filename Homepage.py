import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Image Cloud Homepage", 
    page_icon="🏠", 
    layout="wide"
)
st.title("Welcome to the Image Cloud Homepage")
st.write("This is the homepage of the Image Cloud application. Navigate through the app using the sidebar.")
