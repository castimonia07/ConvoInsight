# import whisper
# import os

# SARVAM_API_KEY=os.getenv("SARVAM_API_KEY")
# SARVAM_STT_MODEL=os.getenv("SARVAM_STT_MODEL")

# WHISPER_MODEL=os.getenv("WHISPER_MODEL", "base")  ## default model is small, you can change it to tiny, base, medium, large, etc. based on your requirements and system capabilities.

# import torch
# import whisper

# _model = None

# def load_model():
#     global _model

#     if _model is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"
#         print(f"Loading Whisper model: {WHISPER_MODEL} on {device}...")
#         _model = whisper.load_model(WHISPER_MODEL, device=device)

#     return _model


# ## Transcribe the audio chunk using the loaded Whisper model

# def transcribe_chunk(chunk_path:str,translate:bool=False)->str:
#     model=load_model()

#     task="translate" if translate else "transcribe"  # Determine the task based on the translate flag if translate else "transcribe"

#     result= model.transcribe(chunk_path,task=task)  ## Transcribe the audio chunk using the loaded Whisper model

#     return result["text"]  ## Return the transcribed text from the result dictionary



# ## Transcribe all audio chunks and combine the transcriptions into a single string

# def transcribe_all(chunks:list,language="english")->str:

#     full_transcription=""  ## Initialize an empty string to hold the full transcription

#     for i,chunk in enumerate(chunks):
#         print(f"Transcribing chunk {i+1}")
#         text=transcribe_chunk(chunk,translate=(language.lower()!="english"))  ## Transcribe the current chunk, translating if the language is not English

#         full_transcription+=text+" "  ## Append the transcribed text of the current chunk to the full transcription

#     return full_transcription  ## Return the full transcription after stripping any leading/trailing whitespace










import whisper
import os
import torch

# --------------------------------------------------
# Configuration
# --------------------------------------------------

# Whisper model can be configured through the .env file.
# Available options include tiny, base, small, medium and large.
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# Load the model only once to avoid reloading it for every chunk.
_model = None


# --------------------------------------------------
# Load Whisper Model
# --------------------------------------------------

def load_model():
    """
    Load Whisper once and reuse the same model.
    Automatically selects GPU if CUDA is available.
    """
    global _model

    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading Whisper model: {WHISPER_MODEL} on {device}...")

        _model = whisper.load_model(
            WHISPER_MODEL,
            device=device
        )

    return _model


# --------------------------------------------------
# Transcribe a Single Audio Chunk
# --------------------------------------------------

def transcribe_chunk(
    chunk_path: str,
    translate: bool = False,
    chunk_offset: float = 0.0
) -> dict:
    """
    Transcribe one audio chunk and preserve timestamps.

    Args:
        chunk_path: Path to the audio chunk.
        translate: Translate speech into English if True.
        chunk_offset: Start time of this chunk in the original recording.

    Returns:
        Dictionary containing:
        - text: Complete chunk transcription.
        - segments: Timestamped transcript segments.
    """

    model = load_model()

    # Select transcription or translation task.
    task = "translate" if translate else "transcribe"

    # Whisper returns both complete text and timestamped segments.
    result = model.transcribe(
        chunk_path,
        task=task,
        verbose=False
    )

    # Preserve each segment and convert local timestamps
    # into timestamps relative to the original recording.
    segments = []

    for segment in result.get("segments", []):

        local_start = float(segment["start"])
        local_end = float(segment["end"])

        segments.append({
            "text": segment["text"].strip(),

            # Original recording timestamps.
            "start": round(chunk_offset + local_start, 3),
            "end": round(chunk_offset + local_end, 3),

            # Keep local timestamps for debugging.
            "local_start": round(local_start, 3),
            "local_end": round(local_end, 3)
        })

    return {
        "text": result["text"].strip(),
        "segments": segments
    }


# --------------------------------------------------
# Transcribe All Audio Chunks
# --------------------------------------------------

def transcribe_all(
    chunks: list,
    language: str = "english",
    chunk_offsets: list = None
) -> dict:
    """
    Transcribe all audio chunks and combine their results.

    Args:
        chunks: List of audio chunk paths.
        language: Source language.
        chunk_offsets: Starting time of each chunk in the
                       original recording, in seconds.

    Returns:
        Dictionary containing:
        - text: Complete transcript.
        - segments: Timestamped segments from all chunks.
    """

    full_transcription = ""
    all_segments = []

    # If offsets are not provided, timestamps remain
    # relative to individual chunks. Do not treat them
    # as global recording timestamps.
    if chunk_offsets is None:
        chunk_offsets = [0.0] * len(chunks)

    if len(chunk_offsets) != len(chunks):
        raise ValueError(
            "Number of chunk offsets must match number of chunks."
        )

    # Translate non-English speech into English,
    # matching the behavior of the previous implementation.
    translate = language.lower() != "english"

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i + 1}/{len(chunks)}")

        # Get the starting position of this chunk
        # in the original recording.
        offset = float(chunk_offsets[i])

        # Transcribe the current chunk.
        chunk_result = transcribe_chunk(
            chunk_path=chunk,
            translate=translate,
            chunk_offset=offset
        )

        # Combine the complete transcript.
        full_transcription += chunk_result["text"] + " "

        # Preserve all timestamped segments.
        for segment in chunk_result["segments"]:
            segment["chunk_index"] = i
            all_segments.append(segment)

    return {
        "text": full_transcription.strip(),
        "segments": all_segments
    }
