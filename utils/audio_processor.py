import os
import yt_dlp 
from pydub import AudioSegment
import os


## folder to store downloaded audio files
DOWNLOAD_DIR="downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url:str)->str:
    output_path = os.path.join(DOWNLOAD_DIR, '%(title)s.%(ext)s')   ##name of the downloaded file will be the title of the video
    ydl_opts={
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors":[
            {
                "key":"FFmpegExtractAudio",
                "preferredcodec":"mp3",
                "preferredquality":"192"
            }
        ],
        "quiet": True,  ## This option suppresses the output of the download process(download progress, etc.) to keep the console clean and focused on essential information.(bars download wale)
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info=ydl.extract_info(url, download=True)
        filename=ydl.prepare_filename(info).replace(".webm", ".mp3").replace(".m4a", ".mp3")  ## Replace the extension with .mp3
    return filename


# data = download_youtube_audio("https://youtu.be/BOY65Sw8xL0")
# print(data)

import os
import subprocess


import os
import subprocess

def convert_to_wav(input_path: str) -> str:
    """Convert audio to 16kHz mono WAV and return output path."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"

    # Pydub standard loading aur formatting parameters
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")

    return output_path

# data_final = convert_to_wav(data)
# print(data_final)

## Chunking the audio into smaller segments for processing

def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000  ## chunk size in milliseconds
    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk_filename = f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        
        # Pydub natively handles array slicing syntax [start:end] millisecond scales me
        end = start + chunk_ms
        chunk_segment = audio[start:end]
        
        # Properties parent audio se inherit ho jati hain automatically
        chunk_segment.export(chunk_filename, format="wav")
        
        chunks.append(chunk_filename)
    return chunks 

# print(chunk_audio(data_final, chunk_minutes=10))


''' Aisa hua hai ki agar audio ka size 25 mins hai aur chunk size 10 mins hai, 
toh first chunk 0 to 10 mins ka hoga, second chunk 10 to 20 mins ka 
hoga aur third chunk 20 to 25 mins ka hoga. Is tarah se audio ko chhote 
segments mein tod diya jata hai taki processing aasaan ho jaye.
Also ye saare operations mili second me perform ho rhe hai.
'''

def process_input(source:str)->list:
    """Process the input source (YouTube URL or local file path) and return a list of audio chunks."""
    if source.startswith("http://") or source.startswith("https://"):
        print(f"Downloading audio from YouTube URL: {source}")
        wav_path = download_youtube_audio(source)
    else:
        print(f"Processing local audio file: {source}")
        wav_path = source  # Assuming it's a local file path

    wav_path = convert_to_wav(wav_path)
    chunks = chunk_audio(wav_path, chunk_minutes=10)
    return chunks



