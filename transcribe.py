import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
# Settings
SAMPLE_RATE = 16000
SECONDS = 10
# Load Whisper model
print("Loading Whisper model...")
model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)
# Record voice
print("Recording started. Speak in English!")
audio = sd.rec(
    int(SECONDS * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="int16"
)
sd.wait()
# Save audio
write("recording.wav", SAMPLE_RATE, audio)
print("Recording completed!")
print("Converting speech to text...")
# Transcribe English speech
segments, info = model.transcribe(
    "recording.wav",
    language="en",
    beam_size=5
)
print("\nDetected language:", info.language)
print("\nYour English Text:")
for segment in segments:
    print(segment.text)
print("\nTranscription completed successfully!")