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



from dotenv import load_dotenv
import uuid
from pathlib import Path

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.rag_engine import build_rag_chain, ask_question
from core.summarize import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_decisions,
    extract_questions
)

# Load API keys and other environment variables from .env
load_dotenv()


def save_evaluation_transcript(
    transcript: str,
    meeting_id: str
) -> Path:
    """
    Save the complete original transcript for RAG evaluation.

    Each transcript is stored using its unique meeting ID.
    This allows us to trace evaluation questions back to
    the original meeting transcript.
    """

    # Resolve the transcript directory relative to this file.
    # This avoids issues when the application is launched
    # from a different working directory.
    transcript_dir = (
        Path(__file__).resolve().parent
        / "evaluation"
        / "dataset"
        / "transcripts"
    )

    # Create the directory automatically if it doesn't exist.
    transcript_dir.mkdir(parents=True, exist_ok=True)

    # Use the meeting ID as the transcript filename.
    transcript_path = transcript_dir / f"{meeting_id}.txt"

    # Save the original transcript without changing its content.
    transcript_path.write_text(
        transcript,
        encoding="utf-8"
    )

    print(f"Evaluation transcript saved: {transcript_path}")

    return transcript_path


def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting ConvoInsight...")

    # Generate a unique ID to identify this meeting throughout the pipeline
    meeting_id = f"meeting_{uuid.uuid4().hex[:12]}"

    print(f"Meeting ID: {meeting_id}")

    # Step 1: Extract and process audio from YouTube URL or local file
    chunks = process_input(source)

    # Step 2: Convert audio chunks into a complete transcript using Whisper
    transcript = transcribe_all(chunks)

    print("Raw transcription (first 500 characters):", transcript[:500])

    # Step 2A: Save the complete transcript for future evaluation
    # This happens before summarization or RAG chunking.
    save_evaluation_transcript(transcript, meeting_id)

    # Step 3: Generate structured meeting insights from the transcript
    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = extract_action_items(transcript)
    decisions = extract_decisions(transcript)
    questions = extract_questions(transcript)

    # Step 4: Build the vector store and RAG chain for this specific meeting
    rag_chain = build_rag_chain(
        transcript=transcript,
        meeting_id=meeting_id,
        source=source
    )

    # Return all meeting information, including its unique ID
    return {
        "meeting_id": meeting_id,
        "source": source,
        "transcript": transcript,
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain
    }


if __name__ == "__main__":

    # Get meeting source and preferred language from the user
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hindi): ").strip() or "english"

    # Execute the complete meeting processing pipeline
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"\nMeeting ID: {result['meeting_id']}")
    print(f"\nTitle: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nAction Items:\n{result['action_items']}")
    print(f"\nDecisions:\n{result['decisions']}")
    print(f"\nOpen Questions:\n{result['questions']}")
    print("=" * 60)

    # Start an interactive RAG-based conversation about this meeting
    print("\nChat with your meeting (type 'exit' to quit)")

    rag_chain = result["rag_chain"]

    while True:
        question = input("\nYou: ").strip()

        # Stop the conversation when the user enters an exit command
        if question.lower() in ["exit", "quit", "q"]:
            print("Exiting ConvoInsight...")
            break

        if not question:
            continue

        # Retrieve relevant meeting context and generate an answer
        answer = ask_question(rag_chain, question)

        print(f"\nAssistant: {answer}")
