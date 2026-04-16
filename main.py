import os
import sounddevice as sd
import scipy.io.wavfile as wav
from faster_whisper import WhisperModel
from groq import Groq
from dotenv import load_dotenv
import pyttsx3


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in .env")

print("Loading Whisper model...")
whisper_model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

groq_client = Groq(api_key=GROQ_API_KEY)


engine = pyttsx3.init()
engine.setProperty('rate', 170)


def record_audio(filename="input.wav", duration=4, fs=16000):
    print("\n Listening...")

    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    wav.write(filename, fs, recording)

def speech_to_text(audio_file):
    segments, _ = whisper_model.transcribe(audio_file)
    text = " ".join([seg.text for seg in segments]).strip()

    print("You said:", text)
    return text


def process_with_groq(text):
    models = [
        "llama-3.1-8b-instant",
        "llama-3.1-70b-versatile"
    ]

    for model in models:
        try:
            response = groq_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful voice assistant."},
                    {"role": "user", "content": text}
                ],
                temperature=0.7
            )

            reply = response.choices[0].message.content
            print(":", reply)
            return reply

        except Exception as e:
            print(f"{model} failed:", e)

    return "Sorry, all models failed."


def text_to_speech(text):
    engine.say(text)
    engine.runAndWait()


def run_assistant():
    print(" Voice assistant started (say 'break' to stop)\n")

    while True:
        record_audio()

        user_text = speech_to_text("input.wav")

        if not user_text:
            continue

        if any(word in user_text.lower() for word in ["break", "stop", "exit", "quit"]):
            print("Stopping assistant...")
            text_to_speech("Goodbye!")
            break

        response = process_with_groq(user_text)
        text_to_speech(response)


if __name__ == "__main__":
    run_assistant()