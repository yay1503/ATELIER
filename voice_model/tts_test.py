import time
import torch
import soundfile as sf
from chatterbox.tts_turbo import ChatterboxTurboTTS
import perth

class _NoOpWatermarker:
    def apply_watermark(self, wav, *args, **kwargs):
        return wav

perth.PerthImplicitWatermarker = _NoOpWatermarker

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
    sf.write(filename, wav.squeeze().cpu().numpy(), model.sr)
    print(f"Saved {filename} in {dt:.2f}s")