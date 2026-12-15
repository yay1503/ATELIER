import time
import torch
import torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS

print("CUDA available:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ChatterboxTurboTTS.from_pretrained(device=device)

samples = [
    ("chill.wav", "On it. [chuckle] Opening Spotify for you now."),
    ("annoyed.wav", "[sigh] Seriously? Closing Chrome again. You had like forty tabs open."),
]

for filename, text in samples:
    t0 = time.time()
    wav = model.generate(text)
    dt = time.time() - t0
    ta.save(filename, wav, model.sr)
    print(f"Saved {filename} in {dt:.2f}s")