import torch
from TTS.api import TTS
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
tts_model = TTS("tts_models/en/ljspeech/fast_pitch").to(device)

def run_tts(text):
    os.makedirs("outputs/tts_audio", exist_ok=True)
    output_path = "outputs/tts_audio/output.wav"
    tts_model.tts_to_file(text=text, file_path=output_path)
    return output_path
