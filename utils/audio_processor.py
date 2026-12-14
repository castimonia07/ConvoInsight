# import os
# import yt_dlp 
# from pydub import AudioSegment
# import os


# ## folder to store downloaded audio files
# DOWNLOAD_DIR="downloads"
# os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# def download_youtube_audio(url:str)->str:
#     output_path = os.path.join(DOWNLOAD_DIR, '%(title)s.%(ext)s')   ##name of the downloaded file will be the title of the video
#     ydl_opts={
#         "format": "bestaudio/best",
#         "outtmpl": output_path,
#         "postprocessors":[
#             {
#                 "key":"FFmpegExtractAudio",
#                 "preferredcodec":"mp3",
#                 "preferredquality":"192"
#             }
#         ],
#         "quiet": True,  ## This option suppresses the output of the download process(download progress, etc.) to keep the console clean and focused on essential information.(bars download wale)
#     }

#     with yt_dlp.YoutubeDL(ydl_opts) as ydl:
#         info=ydl.extract_info(url, download=True)
#         filename=ydl.prepare_filename(info).replace(".webm", ".mp3").replace(".m4a", ".mp3")  ## Replace the extension with .mp3
#     return filename


# # data = download_youtube_audio("https://youtu.be/BOY65Sw8xL0")
# # print(data)

# import os
# import subprocess


# import os
# import subprocess

# def convert_to_wav(input_path: str) -> str:
#     """Convert audio to 16kHz mono WAV and return output path."""
#     output_path = os.path.splitext(input_path)[0] + "_converted.wav"

#     # Pydub standard loading aur formatting parameters
#     audio = AudioSegment.from_file(input_path)
#     audio = audio.set_channels(1).set_frame_rate(16000)
#     audio.export(output_path, format="wav")

#     return output_path

# # data_final = convert_to_wav(data)
# # print(data_final)

# ## Chunking the audio into smaller segments for processing

# def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
#     audio = AudioSegment.from_wav(wav_path)
#     chunk_ms = chunk_minutes * 60 * 1000  ## chunk size in milliseconds
#     chunks = []
#     for i, start in enumerate(range(0, len(audio), chunk_ms)):
#         chunk_filename = f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        
#         # Pydub natively handles array slicing syntax [start:end] millisecond scales me
#         end = start + chunk_ms
#         chunk_segment = audio[start:end]
        
#         # Properties parent audio se inherit ho jati hain automatically
#         chunk_segment.export(chunk_filename, format="wav")
        
#         chunks.append(chunk_filename)
#     return chunks 

# # print(chunk_audio(data_final, chunk_minutes=10))


# ''' Aisa hua hai ki agar audio ka size 25 mins hai aur chunk size 10 mins hai, 
# toh first chunk 0 to 10 mins ka hoga, second chunk 10 to 20 mins ka 
# hoga aur third chunk 20 to 25 mins ka hoga. Is tarah se audio ko chhote 
# segments mein tod diya jata hai taki processing aasaan ho jaye.
# Also ye saare operations mili second me perform ho rhe hai.
# '''

# def process_input(source:str)->list:
#     """Process the input source (YouTube URL or local file path) and return a list of audio chunks."""
#     if source.startswith("http://") or source.startswith("https://"):
#         print(f"Downloading audio from YouTube URL: {source}")
#         wav_path = download_youtube_audio(source)
#     else:
#         print(f"Processing local audio file: {source}")
#         wav_path = source  # Assuming it's a local file path

#     wav_path = convert_to_wav(wav_path)
#     chunks = chunk_audio(wav_path, chunk_minutes=10)
#     return chunks






import os
import yt_dlp
from pydub import AudioSegment


# --------------------------------------------------
# Configuration
# --------------------------------------------------

# Folder where downloaded and processed audio files are stored.
DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


# --------------------------------------------------
# Download YouTube Audio
# --------------------------------------------------

def download_youtube_audio(url: str) -> str:
    """
    Download audio from a YouTube URL and convert it to MP3.

    Returns:
        Path of the downloaded MP3 file.
    """

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(title)s.%(ext)s"
    )

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192"
            }
        ],
        "quiet": True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

        # Get the final MP3 file path.
        filename = ydl.prepare_filename(info)
        filename = os.path.splitext(filename)[0] + ".mp3"

    return filename


# --------------------------------------------------
# Convert Audio to WAV
# --------------------------------------------------

def convert_to_wav(input_path: str) -> str:
    """
    Convert audio into mono, 16 kHz WAV format.

    This format is suitable for Whisper transcription.
    """

    output_path = (
        os.path.splitext(input_path)[0] + "_converted.wav"
    )

    audio = AudioSegment.from_file(input_path)

    # Convert to mono and 16 kHz sample rate.
    audio = audio.set_channels(1).set_frame_rate(16000)

    audio.export(output_path, format="wav")

    return output_path


# --------------------------------------------------
# Split Audio into Chunks
# --------------------------------------------------

def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10,
    return_offsets: bool = False
):
    """
    Split audio into smaller chunks.

    Each chunk also gets an offset representing its
    starting position in the original recording.

    Args:
        wav_path: Path to the WAV audio file.
        chunk_minutes: Duration of each chunk in minutes.
        return_offsets: If True, return chunk paths and offsets.

    Returns:
        Default:
            List of chunk file paths.

        If return_offsets=True:
            Tuple (chunks, chunk_offsets).
    """

    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be greater than zero.")

    audio = AudioSegment.from_wav(wav_path)

    # Convert chunk duration into milliseconds.
    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []
    chunk_offsets = []

    # Split the recording into sequential chunks.
    for i, start in enumerate(range(0, len(audio), chunk_ms)):

        # Calculate the end position of the current chunk.
        end = min(start + chunk_ms, len(audio))

        # Extract the audio segment.
        chunk_segment = audio[start:end]

        chunk_filename = (
            f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        )

        chunk_segment.export(chunk_filename, format="wav")

        # Store the chunk path.
        chunks.append(chunk_filename)

        # Convert original recording start time
        # from milliseconds into seconds.
        chunk_offsets.append(round(start / 1000, 3))

        print(
            f"Created chunk {i}: "
            f"{start / 1000:.2f}s - {end / 1000:.2f}s"
        )

    # Preserve compatibility with existing callers.
    if return_offsets:
        return chunks, chunk_offsets

    return chunks


# --------------------------------------------------
# Process Input
# --------------------------------------------------

def process_input(
    source: str,
    return_offsets: bool = False
):
    """
    Process a YouTube URL or local audio file.

    Downloads (if required), converts and splits audio.

    Args:
        source: YouTube URL or local file path.
        return_offsets: Whether to return chunk timestamps.

    Returns:
        Default:
            List of chunk paths.

        If return_offsets=True:
            Tuple (chunks, chunk_offsets).
    """

    if source.startswith(("http://", "https://")):

        print(f"Downloading audio from YouTube URL: {source}")

        audio_path = download_youtube_audio(source)

    else:

        print(f"Processing local audio file: {source}")

        if not os.path.isfile(source):
            raise FileNotFoundError(
                f"Audio file not found: {source}"
            )

        audio_path = source

    # Convert input audio into WAV.
    wav_path = convert_to_wav(audio_path)

    # Split audio and optionally preserve original offsets.
    result = chunk_audio(
        wav_path,
        chunk_minutes=10,
        return_offsets=return_offsets
    )

    return result
