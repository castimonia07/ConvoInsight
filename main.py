from dotenv import load_dotenv
import os
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.rag_engine import build_rag_chain, ask_question
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions


load_dotenv()  # Load environment variables from .env file


def run_pipeline(source:str,language:str="english")->dict:
    print("strating AI video Assistant")

    chunks=process_input(source)

    transcript=transcribe_all(chunks,)
    print("raw transcription (fisrt 500 chars): ",transcript[:500])

    title=generate_title(transcript)

    summary=summarize(transcript)

    action_item=extract_action_items(transcript)

    decisions=extract_decisions(transcript)

    questions=extract_questions(transcript)

    rag_chain=build_rag_chain(transcript)

    return{
        "transcript":transcript,
        "title":title,
        "summary":summary,
        "action_items":action_item,
        "decisions":decisions,
        "questions":questions,
        "rag_chain":rag_chain
    }

if __name__ == "__main__":
    # Phase 1 - Process meeting
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hindi): ").strip() or "english"

    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"\n📌 Title: {result['title']}")
    print(f"\n📝 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Decisions:\n{result['decisions']}")
    print(f"\n❓ Open Questions:\n{result['questions']}")
    print("=" * 60)

    # Phase 2 - Chat with your meeting using RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)")

    rag_chain = result["rag_chain"]

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("Exiting...")
            break

        if not question:
            continue

        answer = ask_question(rag_chain, question)

        print(f"\n🤖 Assistant: {answer}")


