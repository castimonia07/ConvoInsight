import whisper
import os

SARVAM_API_KEY=os.getenv("SARVAM_API_KEY")
SARVAM_STT_MODEL=os.getenv("SARVAM_STT_MODEL")

WHISPER_MODEL=os.getenv("WHISPER_MODEL", "base")  ## default model is small, you can change it to tiny, base, medium, large, etc. based on your requirements and system capabilities.

_model=None

def load_model():
    global _model

    if _model is None:
        print(f"loading whisper model: {WHISPER_MODEL}...")
        _model=whisper.load_model(WHISPER_MODEL,device="cuda")  ## Load the Whisper model on GPU if available, otherwise use CPU
        print("Whisper model loaded successfully.")

    return _model


## Transcribe the audio chunk using the loaded Whisper model

def transcribe_chunk(chunk_path:str,translate:bool=False)->str:
    model=load_model()

    task="translate" if translate else "transcribe"  # Determine the task based on the translate flag if translate else "transcribe"

    result= model.transcribe(chunk_path,task=task)  ## Transcribe the audio chunk using the loaded Whisper model

    return result["text"]  ## Return the transcribed text from the result dictionary



## Transcribe all audio chunks and combine the transcriptions into a single string

def transcribe_all(chunks:list,language="english")->str:

    full_transcription=""  ## Initialize an empty string to hold the full transcription

    for i,chunk in enumerate(chunks):
        print(f"Transcribing chunk {i+1}")
        text=transcribe_chunk(chunk,translate=(language.lower()!="english"))  ## Transcribe the current chunk, translating if the language is not English

        full_transcription+=text+" "  ## Append the transcribed text of the current chunk to the full transcription

    return full_transcription  ## Return the full transcription after stripping any leading/trailing whitespace



