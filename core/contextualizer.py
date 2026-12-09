
import os
import time

from langchain_groq import ChatGroq


class Contextualizer:
    """
    Generates a short contextual description for each
    transcript chunk using the full meeting transcript.
    """

    def __init__(self):

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing.")

        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            groq_api_key=api_key,
            temperature=0
        )

    def generate_context(self, transcript, chunk):

        prompt = f"""
You are preparing a transcript chunk for a RAG system.

Your task is to write a short context explaining where this
chunk fits within the overall meeting.

Use ONLY information supported by the transcript.

Rules:
1. Identify the relevant topic being discussed.
2. Resolve references such as "it", "they", or "this" only
   when the transcript makes their meaning clear.
3. Preserve important names, entities and technical terms.
4. Do not add facts or assumptions.
5. Keep the context to 1-3 sentences.
6. Return only the contextual description.

FULL MEETING TRANSCRIPT:
{transcript}

TARGET CHUNK:
{chunk}

CONTEXT:
"""

        for attempt in range(3):

            try:

                response = self.llm.invoke(prompt)

                return response.content.strip()

            except Exception as error:

                message = str(error).lower()

                is_rate_limit = (
                    "429" in message
                    or "rate limit" in message
                )

                if not is_rate_limit or attempt == 2:
                    raise

                wait_time = 15 * (2 ** attempt)

                print(
                    f"Contextualization rate limit. "
                    f"Retrying in {wait_time}s..."
                )

                time.sleep(wait_time)
