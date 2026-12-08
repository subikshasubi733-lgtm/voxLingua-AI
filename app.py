import streamlit as st
import ollama
import tempfile
import os
from faster_whisper import WhisperModel

st.set_page_config(
    page_title="VoxLingua AI",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ VoxLingua AI")
st.subheader("Your Free Multilingual AI Assistant")

@st.cache_resource
def load_whisper():
    return WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

# Load local AI
st.info("Loading local AI models...")

try:
    whisper = load_whisper()
    st.success("Audio transcription ready!")
except Exception as e:
    st.error(f"Whisper error: {e}")
    st.stop()

# Two main features
tab1, tab2 = st.tabs(["🎤 Audio Transcription", "🤖 AI Chatbot"])

# AUDIO TRANSCRIPTION
with tab1:
    st.header("Audio to Text")

    audio = st.file_uploader(
        "Upload your audio",
        type=["wav", "mp3", "m4a"]
    )

    if audio and st.button("Transcribe Audio"):
        extension = os.path.splitext(audio.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp:
            temp.write(audio.getvalue())
            audio_path = temp.name

        try:
            with st.spinner("Transcribing audio..."):
                segments, info = whisper.transcribe(
                    audio_path,
                    task="translate",
                    beam_size=5
                )

                transcript = " ".join(
                    segment.text.strip()
                    for segment in segments
                )

            st.success("Transcription completed!")
            st.write("Detected language:", info.language)
            st.subheader("Transcription Result")
            st.text_area(
                "Your Text",
                transcript,
                height=250
            )

            st.download_button(
                "Download Transcript",
                transcript,
                file_name="transcript.txt"
            )

        except Exception as e:
            st.error(f"Transcription error: {e}")

        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)

# AI CHATBOT
with tab2:
    st.header("VoxLingua AI Chatbot")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input("Ask me anything...")

    if prompt:
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.write(prompt)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = ollama.chat(
                        model="qwen2.5:3b",
                        messages=st.session_state.messages
                    )

                    answer = response["message"]["content"]
                    st.write(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.error(f"Chatbot error: {e}")