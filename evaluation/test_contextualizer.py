
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from core.contextualizer import Contextualizer


def main():

    # Load an existing meeting transcript.
    transcript_path = (
        PROJECT_ROOT
        / "evaluation"
        / "dataset"
        / "transcripts"
        / "meeting_001.txt"
    )

    if not transcript_path.exists():
        raise FileNotFoundError(transcript_path)

    transcript = transcript_path.read_text(encoding="utf-8")

    # Generate chunks using the same configuration as vector_store.py.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(transcript)

    if not chunks:
        raise ValueError("No chunks generated from transcript.")

    print(f"Total transcript chunks: {len(chunks)}")

    # Test only the first chunk.
    original_chunk = chunks[0]

    contextualizer = Contextualizer()

    print("\n" + "=" * 60)
    print("ORIGINAL CHUNK")
    print("=" * 60)
    print(original_chunk)

    print("\nGenerating context...")

    generated_context = contextualizer.generate_context(
        transcript=transcript,
        chunk=original_chunk
    )

    print("\n" + "=" * 60)
    print("GENERATED CONTEXT")
    print("=" * 60)
    print(generated_context)

    print("\n" + "=" * 60)
    print("CONTEXTUALIZED CHUNK")
    print("=" * 60)

    print(generated_context + "\n\n" + original_chunk)

    # Save test output for inspection.
    output_path = (
        PROJECT_ROOT
        / "evaluation"
        / "results"
        / "contextualizer_test.txt"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        f"ORIGINAL CHUNK:\n{original_chunk}\n\n"
        f"GENERATED CONTEXT:\n{generated_context}\n\n"
        f"CONTEXTUALIZED CHUNK:\n"
        f"{generated_context}\n\n{original_chunk}",
        encoding="utf-8"
    )

    print(f"\nTest output saved to: {output_path}")


if __name__ == "__main__":
    main()
