
import io
import os

import soundfile as sf
from groq import Groq


MODEL_NAME = "whisper-large-v3-turbo"
SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 60


def transcribe_audio(audio_bytes: bytes, filename: str = "voice_input.wav") -> str:
    """
    Transcribe an uploaded audio recording using Groq Whisper.

    Returns plain text for the existing FinalV text pipeline.
    """
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not configured.")

    if not audio_bytes:
        raise ValueError("The uploaded audio is empty.")

    # Validate and inspect the uploaded audio.
    try:
        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
            always_2d=True,
        )
    except Exception as exc:
        raise ValueError(
            "The audio could not be decoded. Upload a supported audio file."
        ) from exc

    duration = len(audio) / sample_rate

    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(
            f"Audio must be no longer than {MAX_AUDIO_SECONDS} seconds."
        )

    # Convert to mono if the recording has multiple channels.
    mono = audio.mean(axis=1)

    # Resample to 16 kHz when needed.
    if sample_rate != SAMPLE_RATE:
        import numpy as np
        from scipy.signal import resample_poly
        from math import gcd

        divisor = gcd(sample_rate, SAMPLE_RATE)
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32)

    # Construct an in-memory WAV file.
    wav_buffer = io.BytesIO()
    sf.write(
        wav_buffer,
        mono,
        SAMPLE_RATE,
        format="WAV",
    )
    wav_buffer.seek(0)

    client = Groq()

    result = client.audio.transcriptions.create(
        file=(filename.rsplit(".", 1)[0] + ".wav",
              wav_buffer.getvalue(),
              "audio/wav"),
        model=MODEL_NAME,
        language="en",
        response_format="text",
        temperature=0,
    )

    transcript = str(result).strip()

    if not transcript:
        raise ValueError("Whisper did not return any speech text.")

    return transcript
