# from dotenv import load_dotenv
# import os
# from utils.audio_processor import process_input
# from core.transcriber import transcribe_all
# from core.rag_engine import build_rag_chain, ask_question
# from core.summarize import summarize, generate_title
# from core.extractor import extract_action_items, extract_decisions, extract_questions


# load_dotenv()  # Load environment variables from .env file


# def run_pipeline(source:str,language:str="english")->dict:
#     print("strating AI video Assistant")

#     chunks=process_input(source)

#     transcript=transcribe_all(chunks,)
#     print("raw transcription (fisrt 500 chars): ",transcript[:500])

#     title=generate_title(transcript)

#     summary=summarize(transcript)

#     action_item=extract_action_items(transcript)

#     decisions=extract_decisions(transcript)

#     questions=extract_questions(transcript)

#     rag_chain=build_rag_chain(transcript)

#     return{
#         "transcript":transcript,
#         "title":title,
#         "summary":summary,
#         "action_items":action_item,
#         "decisions":decisions,
#         "questions":questions,
#         "rag_chain":rag_chain
#     }

# if __name__ == "__main__":
#     # Phase 1 - Process meeting
#     source = input("Enter YouTube URL or local file path: ").strip()
#     language = input("Language (english/hindi): ").strip() or "english"

#     result = run_pipeline(source, language)

#     print("\n" + "=" * 60)
#     print(f"\n📌 Title: {result['title']}")
#     print(f"\n📝 Summary:\n{result['summary']}")
#     print(f"\n✅ Action Items:\n{result['action_items']}")
#     print(f"\n🔑 Decisions:\n{result['decisions']}")
#     print(f"\n❓ Open Questions:\n{result['questions']}")
#     print("=" * 60)

#     # Phase 2 - Chat with your meeting using RAG
#     print("\n💬 Chat with your meeting (type 'exit' to quit)")

#     rag_chain = result["rag_chain"]

#     while True:
#         question = input("\nYou: ").strip()

#         if question.lower() in ["exit", "quit", "q"]:
#             print("Exiting...")
#             break

#         if not question:
#             continue

#         answer = ask_question(rag_chain, question)

#         print(f"\n🤖 Assistant: {answer}")





import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.rag_engine import build_rag_chain, ask_question
from core.summarize import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_decisions,
    extract_questions,
)

load_dotenv()


def save_evaluation_transcript(meeting_id: str, transcript: str) -> None:
    """Save transcript for the evaluation dataset."""
    transcript_dir = Path("evaluation/dataset/transcripts")
    transcript_dir.mkdir(parents=True, exist_ok=True)

    transcript_path = transcript_dir / f"{meeting_id}.txt"
    transcript_path.write_text(transcript, encoding="utf-8")


def run_pipeline(source: str, language: str = "english") -> dict:
    """
    Process audio/video and generate meeting intelligence.

    Returns transcript text, timestamped segments, meeting insights,
    and the RAG chain.
    """

    # 1. Generate a unique ID for this meeting
    meeting_id = str(uuid.uuid4())

    print("\n[1/6] Processing audio/video...")

    # Get audio chunks and their starting offsets in the original recording.
    chunks, chunk_offsets = process_input(
        source,
        return_offsets=True,
    )

    print(f"Created {len(chunks)} audio chunks.")

    # 2. Transcribe chunks and preserve global timestamps
    print("\n[2/6] Transcribing audio...")

    transcription_result = transcribe_all(
        chunks=chunks,
        language=language,
        chunk_offsets=chunk_offsets,
    )

    transcript = transcription_result["text"]
    transcript_segments = transcription_result["segments"]

    if not transcript.strip():
        raise ValueError("Transcription is empty. Cannot continue.")

    print(f"Transcription completed: {len(transcript_segments)} segments.")

    # Save transcript for evaluation
    save_evaluation_transcript(meeting_id, transcript)

    # 3. Generate meeting title and summary
    print("\n[3/6] Generating meeting summary...")

    title = generate_title(transcript)
    meeting_summary = summarize(transcript)

    # 4. Extract meeting insights
    print("\n[4/6] Extracting meeting insights...")

    action_items = extract_action_items(transcript)
    decisions = extract_decisions(transcript)
    questions = extract_questions(transcript)

    # 5. Build timestamp-aware RAG pipeline
    print("\n[5/6] Building RAG pipeline...")

    rag_chain = build_rag_chain(
        transcript=transcript,
        meeting_id=meeting_id,
        source=source,
        transcript_segments=transcript_segments,
    )

    print("\n[6/6] Pipeline completed successfully.")

    return {
        "meeting_id": meeting_id,
        "source": source,
        "transcript": transcript,
        "transcript_segments": transcript_segments,
        "title": title,
        "summary": meeting_summary,
        "action_items": action_items,
        "decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    source = input("Enter YouTube URL or local media path: ").strip()

    language = input(
        "Enter language (english/hindi): "
    ).strip().lower() or "english"

    try:
        result = run_pipeline(source, language)

        print("\n" + "=" * 60)
        print("MEETING TITLE")
        print("=" * 60)
        print(result["title"])

        print("\nMEETING SUMMARY")
        print("=" * 60)
        print(result["summary"])

        print("\nACTION ITEMS")
        print("=" * 60)
        print(result["action_items"])

        print("\nDECISIONS")
        print("=" * 60)
        print(result["decisions"])

        print("\nOPEN QUESTIONS")
        print("=" * 60)
        print(result["questions"])

        print("\nCHAT WITH YOUR MEETING (type 'exit' to stop)")
        print("=" * 60)

        while True:
            question = input("\nYou: ").strip()

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                continue

            answer = ask_question(result["rag_chain"], question)
            print(f"\nConvoInsight: {answer}")

    except Exception as error:
        print(f"\nPipeline failed: {error}")
        raise
