# ConvoInsight

**AI-Powered Meeting & Video Intelligence Assistant**

ConvoInsight is an end-to-end multimodal intelligence platform that converts long-form meeting recordings and video content into structured, actionable knowledge. By combining speech-to-text processing, map-reduce summarization, dedicated analytical extraction chains, and a grounded Retrieval-Augmented Generation (RAG) conversational pipeline, ConvoInsight transforms raw audio and video into concise executive summaries, itemized action points, key decisions, open questions, and an interactive knowledge assistant.

---

## Table of Contents

- [Overview](#overview)
- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [Core Components & Pipeline](#core-components--pipeline)
  - [1. Audio/Video Ingestion & Signal Conditioning](#1-audiovideo-ingestion--signal-conditioning)
  - [2. Speech-to-Text & Translation](#2-speech-to-text--translation)
  - [3. Hierarchical Summarization & Knowledge Extraction](#3-hierarchical-summarization--knowledge-extraction)
  - [4. Vector Storage & Grounded RAG Engine](#4-vector-storage--grounded-rag-engine)
- [User Interfaces](#user-interfaces)
  - [Streamlit Web Application](#streamlit-web-application)
  - [Interactive Command Line Interface](#interactive-command-line-interface)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation & Environment Setup](#installation--environment-setup)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Execution & Usage Guide](#execution--usage-guide)
- [Design Decisions & Technical Considerations](#design-decisions--technical-considerations)
- [Considerations & Future Enhancements](#considerations--future-enhancements)
- [License & Acknowledgments](#license--acknowledgments)

---

## Overview

Long meetings, webinars, and technical video recordings frequently contain critical decisions, assigned action items, and unresolved technical questions. Reviewing hours of recorded media manually is time-prohibitive, while naive single-pass LLM prompts often fail due to context window limits, hallucination of missing details, or loss of temporal nuance.

ConvoInsight addresses these challenges with a deterministic, multi-stage processing pipeline:

1. **Multimodal Ingestion**: Accepts YouTube URLs, direct file uploads, or local audio/video file paths across major media formats (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.mkv`, `.mov`, `.webm`).
2. **Audio Preprocessing**: Extracts audio streams, resamples to 16 kHz mono WAV, and slices long recordings into manageable time segments to prevent memory exhaustion during inference.
3. **Speech-to-Text & Translation**: Transcribes audio using OpenAI Whisper, with automated translation to English for multilingual recordings (e.g., Hindi).
4. **Hierarchical Summarization**: Implements a Map-Reduce summarization strategy using LangChain Expression Language (LCEL) to synthesize multi-thousand-token transcripts into concise executive briefings.
5. **Precision Extraction**: Deploys task-specific extraction prompts with zero-temperature LLM reasoning to identify action items (with owners and deadlines), finalized decisions, and unanswered questions without hallucination.
6. **Conversational RAG**: Chunks transcripts, generates dense vector embeddings via HuggingFace `all-MiniLM-L6-v2`, indexes them in a persistent Chroma vector database, and executes context-bounded Q&A retrieval.

---

## Key Capabilities

- **Flexible Source Ingestion**: Download audio tracks from YouTube via `yt-dlp` or process local recordings via `pydub` and `ffmpeg`.
- **Audio Conditioning & Segmentation**: Converts varied audio formats into normalized single-channel 16 kHz audio and partitions streams into 10-minute segments for stable batch transcription.
- **Multilingual Transcription**: Powered by OpenAI Whisper with built-in translation to convert foreign speech directly into English transcripts.
- **Map-Reduce Transcript Summarization**: Splits lengthy transcripts into 3,000-character windows, generates local intermediate summaries, and synthesizes a unified executive summary.
- **Structured Knowledge Extraction**:
  - **Action Items**: Extracts explicit tasks, assigned owners, and stated deadlines.
  - **Decisions**: Filters out open debate and captures finalized consensus and agreements.
  - **Open Questions**: Extracts unresolved queries and topics flagged for follow-up.
- **Context-Strict RAG Engine**: Indexes transcript segments in ChromaDB and enforces strict negative constraints to prevent out-of-context hallucinations during Q&A.
- **Interactive Web Interface**: Streamlit dashboard featuring an overview deck, transcript viewer with real-time substring search highlighting, markdown report exports, and an interactive Q&A chat.
- **Headless Terminal Pipeline**: Full CLI entry point for automated batch processing and terminal-based RAG chat.

---

## System Architecture

The following diagram illustrates the complete end-to-end data flow through ConvoInsight, from source media ingestion to knowledge extraction and user interaction:

```mermaid
flowchart TD
    subgraph Ingestion["1. Media Ingestion"]
        YT["YouTube URL"] -->|yt-dlp| MP3["192kbps MP3 Audio"]
        UPLOAD["File Upload (mp4, mkv, wav, etc.)"] --> LOCAL["Local Media Buffer"]
        LOCAL_FILE["Local File Path"] --> LOCAL
        MP3 --> CONV["Audio Preprocessor"]
        LOCAL --> CONV
    end

    subgraph AudioPipeline["2. Audio Conditioning & Slicing"]
        CONV -->|Pydub / FFmpeg| WAV["16 kHz Mono WAV"]
        WAV -->|Time Slicing| CHUNKS["10-Minute Audio Chunks"]
    end

    subgraph STT["3. Speech Recognition & Translation"]
        CHUNKS -->|OpenAI Whisper| WHISPER["Whisper STT Engine<br/>(Transcribe / Translate)"]
        WHISPER -->|Concatenation| TRANSCRIPT["Full Unified Transcript"]
    end

    subgraph Analytics["4. Knowledge Extraction & Summarization"]
        TRANSCRIPT --> TITLE_CHAIN["Title Generation Chain<br/>(First 2,000 chars)"]
        TRANSCRIPT --> SPLIT_SUM["Recursive Text Splitter<br/>(Chunk: 3000, Overlap: 200)"]
        SPLIT_SUM --> MAP_CHAIN["Map Phase: Intermediate Summaries"]
        MAP_CHAIN --> REDUCE_CHAIN["Reduce Phase: Executive Summary"]
        
        TRANSCRIPT --> ACT_CHAIN["Action Items Extractor"]
        TRANSCRIPT --> DEC_CHAIN["Decisions Extractor"]
        TRANSCRIPT --> QUES_CHAIN["Open Questions Extractor"]
    end

    subgraph RAG["5. Vector Indexing & Conversational RAG"]
        TRANSCRIPT --> SPLIT_RAG["Recursive Text Splitter<br/>(Chunk: 500, Overlap: 50)"]
        SPLIT_RAG --> EMBED["HuggingFace Embeddings<br/>(all-MiniLM-L6-v2)"]
        EMBED --> CHROMA[("ChromaDB Vector Store<br/>Collection: meeting_transcripts")]
        
        USER_QUERY["User Question"] --> RETRIEVER["Similarity Retriever (k=5)"]
        CHROMA --> RETRIEVER
        RETRIEVER --> RAG_PROMPT["Grounded Context Prompt"]
        USER_QUERY --> RAG_PROMPT
        RAG_PROMPT --> LLM["Groq LLM / ChatGroq<br/>(gpt-oss-120b)"]
        LLM --> RAG_ANSWER["Context-Grounded Response"]
    end

    subgraph Presentation["6. User Interface Layer"]
        TITLE_CHAIN --> UI_OVERVIEW["Streamlit Overview & Cards"]
        REDUCE_CHAIN --> UI_OVERVIEW
        ACT_CHAIN --> UI_OVERVIEW
        DEC_CHAIN --> UI_OVERVIEW
        QUES_CHAIN --> UI_OVERVIEW
        TRANSCRIPT --> UI_TRANSCRIPT["Transcript Viewer (Search & Highlight)"]
        RAG_ANSWER --> UI_CHAT["Interactive Streamlit Chat"]
        RAG_ANSWER --> CLI_CHAT["CLI Interactive Chat Loop"]
    end
```

---

## Core Components & Pipeline

### 1. Audio/Video Ingestion & Signal Conditioning

- **Module**: `utils/audio_processor.py`
- **Responsibilities**:
  - **YouTube Extraction**: Downloads the audio track at optimal quality using `yt-dlp` and invokes the `FFmpegExtractAudio` post-processor to standardize format.
  - **Signal Standardization**: Ingests audio files and converts them via `pydub.AudioSegment` to 16 kHz sample rate and single-channel mono PCM (`audio.set_channels(1).set_frame_rate(16000)`). This matches Whisper's internal acoustic feature representation (80-channel log-magnitude Mel spectrogram).
  - **Fixed-Interval Slicing**: Splits long audio recordings into 10-minute segments (`chunk_audio`). Slicing preserves audio boundaries, mitigates GPU memory spikes, and allows sequential processing of long sessions without timeout risks.

### 2. Speech-to-Text & Translation

- **Module**: `core/transcriber.py`
- **Responsibilities**:
  - **Model Lifecycle**: Maintains a cached singleton instance of OpenAI Whisper (`base` by default, configurable via `WHISPER_MODEL`) instantiated on GPU via PyTorch CUDA when available.
  - **Cross-Lingual Handling**: When the input language is set to a non-English dialect (such as Hindi), `transcribe_all` sets Whisper's execution task to `translate`. This runs speech recognition and direct cross-lingual translation to English in a single forward pass.
  - **Assembly**: Aggregates output tokens from each audio segment into a complete, clean textual transcript.

```mermaid
sequenceDiagram
    participant AP as Audio Processor
    participant STT as Whisper Transcriber
    participant FS as Local Filesystem

    AP->>FS: Save 10-min segmented WAV files
    loop For each chunk in chunks
        AP->>STT: transcribe_chunk(chunk_path, translate=flag)
        STT->>STT: Load Whisper model (CUDA/CPU)
        STT->>STT: Run acoustic model & beam search
        STT-->>AP: Chunk text segment
    end
    AP->>AP: Concatenate into full transcript
```

### 3. Hierarchical Summarization & Knowledge Extraction

- **Modules**: `core/summarize.py`, `core/extractor.py`
- **Implementation Strategy**:
  - **Map-Reduce Summarization**:
    1. The raw transcript is tokenized into chunks of 3,000 characters with a 200-character overlap using `RecursiveCharacterTextSplitter`.
    2. **Map Phase**: Each chunk is evaluated by a concise extraction prompt to summarize local dialogue, decisions, and points.
    3. **Reduce Phase**: The combined intermediate summaries are compiled and fed to an executive summarization prompt to produce a unified, coherent synthesis.
  - **Title Generation**: Derives an informative title by feeding the first 2,000 characters of the transcript into a specialized title prompt.
  - **Analytical Extraction Chains**:
    - `extract_action_items`: Identifies concrete tasks, assigned owners, and specific deadlines. If none exist, strictly outputs `"None"`.
    - `extract_decisions`: Extracts finalized conclusions, filtering out speculation and active debates.
    - `extract_questions`: Catalogs explicit open questions, unaddressed inquiries, and follow-up discussion points.

### 4. Vector Storage & Grounded RAG Engine

- **Modules**: `core/vector_store.py`, `core/rag_engine.py`
- **Retrieval Pipeline**:
  - **Chunking**: Transcripts are segmented into 500-character passages with 50-character sliding overlaps (`RecursiveCharacterTextSplitter`).
  - **Dense Embedding**: Generates vector representations using HuggingFace's `all-MiniLM-L6-v2` transformer model (384-dimensional embeddings).
  - **Vector Storage**: Stores embeddings in a persistent local Chroma database (`vector_db/meeting_transcripts`).
  - **Retrieval & Grounding**: When a user poses a question:
    1. Chroma performs cosine similarity search, retrieving the top $k=5$ most relevant text passages.
    2. The passages are formatted and injected into a strict system prompt via LangChain Expression Language (LCEL).
    3. The LLM (`openai/gpt-oss-120b` running on Groq) generates an answer strictly constrained by the retrieved context. If the requested information is absent, the system responds: `"I couldn't find that information in the meeting."`

```mermaid
sequenceDiagram
    participant User as User / UI
    participant LCEL as LCEL RAG Chain
    participant DB as ChromaDB
    participant LLM as Groq LLM (gpt-oss-120b)

    User->>LCEL: ask_question(question)
    LCEL->>DB: vector_store.as_retriever(k=5).invoke(question)
    DB-->>LCEL: 5 Relevant Document Chunks
    LCEL->>LCEL: format_docs(chunks)
    LCEL->>LLM: ChatPromptTemplate (Context + Question)
    LLM-->>LCEL: Grounded Answer or Fallback
    LCEL-->>User: Final Response
```

---

## User Interfaces

### Streamlit Web Application

The graphical interface (`app.py`) provides an interactive meeting workspace:

1. **Source Ingestion & Controls**:
   - Radio selector supporting YouTube links, drag-and-drop file upload, and absolute local disk paths.
   - Language selector (`english` or `hindi`).
   - Integrated status indicator displaying pipeline progress.
2. **Overview Dashboard**:
   - Hero header with video title, metadata, word count, and estimated speaking duration.
   - High-priority executive summary container.
   - Visual summary cards displaying badge counts for Action Items, Decisions, and Open Questions.
3. **Dedicated Category Pages**:
   - Distinct sub-views dedicated to exploring specific categories in isolation.
4. **Interactive Transcript Explorer**:
   - Search bar with instant paragraph filtering and yellow `<mark>` substring highlighting.
   - One-click `.txt` transcript download button.
5. **Conversational Chat**:
   - Quick-start suggestion prompt buttons.
   - Message history with conversational assistant streaming (`st.write_stream`).
   - "Clear chat" action.
6. **Export Capabilities**:
   - One-click markdown export generating a formatted `meeting_report.md` report encompassing metadata, executive summary, action items, decisions, questions, and transcript.

### Interactive Command Line Interface

For headless environments and automation, `main.py` provides an interactive terminal workflow:

```bash
$ python main.py
Enter YouTube URL or local file path: https://youtu.be/EXAMPLE_VIDEO
Language (english/hindi): english

Starting AI Video Assistant...
Transcribing chunk 1...
============================================================
📌 Title: Q3 Engineering Planning and Architecture Review
📝 Summary:
- Discussed migration roadmap from legacy database to distributed store...
✅ Action Items:
- Alex to complete load testing by Friday.
🔑 Decisions:
- Approved the transition to vector retrieval for document search.
❓ Open Questions:
- What is the anticipated memory footprint on t4 GPUs?
============================================================

💬 Chat with your meeting (type 'exit' to quit)
You: Who is responsible for load testing?
🤖 Assistant: Alex is responsible for completing the load testing by Friday.
```

---

## Technology Stack

| Layer | Component / Library | Technical Role |
| :--- | :--- | :--- |
| **User Interface** | `streamlit` | Multi-view web application with responsive layout and state management |
| **Language Orchestration** | `langchain`, `langchain-core` | Declarative LCEL chains, prompt templating, and output parsing |
| **Inference Provider** | `langchain-groq` (`ChatGroq`) | Ultra-low latency LLM inference using `openai/gpt-oss-120b` |
| **Alternative LLM Connectors**| `langchain-mistralai`, `langchain-google-genai` | Supported integrations for Mistral AI and Google Gemini |
| **Speech-to-Text** | `openai-whisper` | Local acoustic transcription and multilingual translation |
| **Dense Embeddings** | `sentence-transformers`, `huggingface-hub` | Computes 384-dimensional dense vectors (`all-MiniLM-L6-v2`) |
| **Vector Storage** | `chromadb`, `langchain-chroma` | Persistent local vector indexing and top-$k$ similarity search |
| **Audio Processing** | `pydub`, `ffmpeg-python`, `ffmpeg` | Channel conversion, 16 kHz sample normalization, and 10-minute segmenting |
| **Media Downloader** | `yt-dlp` | Audio extraction and metadata retrieval from YouTube URLs |
| **Environment & Package Mgmt**| `python-dotenv`, `uv`, `pip` | Environment variable isolation and reproducible dependency locking |

---

## Repository Structure

```plaintext
ConvoInsight/
├── app.py                      # Streamlit graphical application and UI rendering
├── main.py                     # Pipeline coordinator and interactive CLI interface
├── test.py                     # Integration test script for running core stages
├── pyproject.toml              # UV / PEP 621 package metadata and dependencies
├── requirements.txt            # Python pip package specifications
├── .env                        # Local API credentials and configuration (git-ignored)
├── .gitignore                  # Git repository exclusion rules
│
├── core/                       # Core analytical and AI logic
│   ├── extractor.py            # Extraction chains for action items, decisions, questions
│   ├── rag_engine.py           # Vector retrieval, LCEL chain definition, Q&A orchestration
│   ├── summarize.py            # Map-reduce transcript summarizer and title generation
│   ├── transcriber.py          # OpenAI Whisper model loader and chunk transcription
│   └── vector_store.py         # Text chunking, HuggingFace embeddings, ChromaDB storage
│
├── utils/                      # Helper utilities
│   └── audio_processor.py      # yt-dlp downloading, WAV normalization, and audio chunking
│
├── downloads/                  # Cache directory for downloaded and normalized audio files
└── vector_db/                  # Persistent SQLite and binary index files for ChromaDB
```

---

## Installation & Environment Setup

### Prerequisites

1. **Python**: Python 3.10+ (tested through Python 3.14).
2. **FFmpeg**: Required by `pydub` and `yt-dlp` for audio decoding and resampling.
   - **Windows** (via Chocolatey or Scoop):
     ```powershell
     choco install ffmpeg
     ```
   - **macOS** (via Homebrew):
     ```bash
     brew install ffmpeg
     ```
   - **Linux** (Debian/Ubuntu):
     ```bash
     sudo apt update && sudo apt install -y ffmpeg
     ```
3. **NVIDIA GPU (Recommended)**: An NVIDIA GPU with CUDA drivers installed accelerates both Whisper transcription and HuggingFace embedding calculations. If running on CPU, the code automatically falls back or can be set to `"cpu"`.

### Installation Steps

Clone the repository and initialize a virtual environment:

```bash
git clone https://github.com/castimonia07/ConvoInsight.git
cd ConvoInsight
```

#### Using `uv` (Recommended)

```bash
uv venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

uv pip install -r requirements.txt
```

#### Using standard `pip`

```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Configuration & Environment Variables

Create a `.env` file in the root directory by referencing the keys below:

```ini
# Primary LLM API Provider (Groq)
GROQ_API_KEY="gsk_..."

# Whisper STT Model Configuration ("tiny", "base", "small", "medium", "large")
WHISPER_MODEL="base"

# Optional Alternative LLM Providers
MISTRAL_API_KEY=""
GEMINI_API_KEY=""
SARVAM_API_KEY=""
SARVAM_STT_MODEL=""
```

### Key Parameter Descriptions

- **`GROQ_API_KEY`**: Authenticates access to Groq's high-speed inference engine, powering `ChatGroq` with `openai/gpt-oss-120b`.
- **`WHISPER_MODEL`**: Configures the model tier for `openai-whisper`. Defaults to `base` (ideal trade-off between memory footprint and accuracy). Can be adjusted to `small` or `medium` for higher accuracy if GPU VRAM allows.

---

## Execution & Usage Guide

### 1. Running the Streamlit Web Application

To launch the web dashboard:

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501`.

1. Select your input mode in the sidebar (**YouTube URL**, **Upload file**, or **Local path**).
2. Choose the source language (**english** or **hindi**).
3. Click **Process video**.
4. Explore the **Overview**, **Action Items**, **Decisions**, **Open Questions**, **Transcript**, or **Chat** tabs.
5. Export the findings via the **Download report (.md)** button in the sidebar.

### 2. Running via Terminal (CLI)

To run the pipeline directly in your console:

```bash
python main.py
```

Follow the prompts to enter a media path or URL and interact with the RAG assistant directly from your terminal.

### 3. Running Test Executions

A standalone validation script is available in `test.py` to verify ingestion, transcription, summarization, and extraction against a sample video:

```bash
python test.py
```

---

## Design Decisions & Technical Considerations

1. **Map-Reduce Summarization vs. Single-Pass Processing**:
   - *Problem*: Meeting transcripts routinely exceed context windows or cause degradation in detail retention when summarized in a single pass.
   - *Solution*: A two-tier Map-Reduce hierarchy. The transcript is chunked into 3,000-character segments, mapped to intermediate bullet summaries, and then reduced into an executive summary.
2. **Audio Slicing (10-Minute Windows)**:
   - *Problem*: Processing multi-hour audio files directly in Whisper can lead to GPU out-of-memory errors or memory fragmentation.
   - *Solution*: Files are normalized to 16 kHz mono WAV and sliced into discrete 10-minute segments, processed sequentially, and combined.
3. **Decoupled Extraction Prompts**:
   - *Problem*: Requesting summaries, tasks, decisions, and questions in a single giant prompt often results in incomplete sections or omissions.
   - *Solution*: Independent LCEL chains execute dedicated, specialized prompts with distinct instruction sets, ensuring zero contamination between decision-making and action-item tracking.
4. **Anti-Hallucination Guardrails in RAG**:
   - *Problem*: LLMs tend to extrapolate beyond transcript contents when answering meeting-related questions.
   - *Solution*: The system prompt explicitly restricts answers to retrieved chunks, forbids outside assumptions, and enforces a strict default fallback: `"I couldn't find that information in the meeting."`
5. **Decoupled Architecture**:
   - The UI layer (`app.py`) functions strictly as a presentation tier over `main.py` and `core/`, allowing the backend to be repurposed for background workers, REST APIs, or scheduled batch jobs without refactoring.

---

## Considerations & Future Enhancements

- **Speaker Diarization**: Integrating speaker recognition (e.g., `pyannote.audio`) to label distinct participants alongside timestamped segments.
- **Asynchronous Task Queue**: Transitioning synchronous pipeline executions to background worker queues (e.g., Celery, Redis) with real-time websocket progress updates for enterprise-scale deployments.
- **Dynamic Chunking Strategies**: Implementing semantic text splitting based on conversational topic shifts rather than fixed character lengths.
- **Hybrid Search**: Combining dense semantic vector retrieval (ChromaDB) with sparse keyword retrieval (BM25) for enhanced lookup of specific technical acronyms and named entities.

---

## License & Acknowledgments

This project is authored by [castimonia07](https://github.com/castimonia07).

- Speech recognition powered by [OpenAI Whisper](https://github.com/openai/whisper).
- Vector orchestration built with [LangChain](https://github.com/langchain-ai/langchain) and [ChromaDB](https://www.trychroma.com/).
- Embedding representations provided by [Sentence Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`).
- Media processing enabled by [yt-dlp](https://github.com/yt-dlp/yt-dlp), [pydub](https://github.com/jiaaro/pydub), and [FFmpeg](https://ffmpeg.org/).
