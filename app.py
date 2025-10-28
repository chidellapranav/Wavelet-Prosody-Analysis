import streamlit as st
import os
from tts import run_tts  # Import your TTS function

# --- Streamlit Page Config ---
st.set_page_config(
    page_title="TTS Prototype",
    page_icon="🗣️",
    layout="centered"
)

# --- Title Section ---
st.title("🗣️ Text-to-Speech (TTS) Prototype")
st.markdown("Generate natural speech from input text using the **FastPitch** model.")

# --- Text Input Section ---
text_input = st.text_area(
    "Enter text to synthesize:",
    placeholder="Type your text here..."
)

# --- Button to Generate Speech ---
if st.button("🎧 Generate Speech"):
    if text_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        st.info("Generating speech using the FastPitch model...")

        try:
            # Run TTS
            audio_path = run_tts(text_input)
            st.audio(audio_path)
            st.success("Speech synthesis completed successfully!")
            st.write(f"Saved output file: `{audio_path}`")
        except Exception as e:
            st.error(f" Error during TTS generation:\n{e}")

# --- Footer ---
st.markdown("---")
st.caption("Developed using Coqui TTS • Powered by NVIDIA FastPitch 🎵")
