import torch
from TTS.api import TTS

# Get device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Init TTS
# This will download the models on the first run
tts = TTS("tts_models/en/ljspeech/fast_pitch")

# Synthesize speech and save to a file
text = "Hello, this is a text to speech synthesis example using TTS library which is using FastPitch model by Nvidia Corp."
tts.tts_to_file(text=text, file_path="output_script.wav")
print(f"\nTTS model being used is {tts.model_name}.")
print("Audio saved to output_script.wav")