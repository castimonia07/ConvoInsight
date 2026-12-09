
# import os

# from pydantic import BaseModel
# from langchain_groq import ChatGroq
# from deepeval.models import DeepEvalBaseLLM


# class GroqJudge(DeepEvalBaseLLM):
#     """
#     Custom DeepEval judge powered by Groq.

#     This model evaluates ConvoInsight's RAG outputs.
#     It is separate from the GPT-OSS generation model.
#     """

#     def __init__(self, model_name="openai/gpt-oss-120b"):

#         self.model_name = model_name

#         # Read the existing Groq API key.
#         api_key = os.getenv("GROQ_API_KEY")

#         if not api_key:
#             raise ValueError("GROQ_API_KEY is missing from .env")

#         # Initialize the judge model with deterministic generation.
#         self.llm = ChatGroq(
#             model=self.model_name,
#             groq_api_key=api_key,
#             temperature=0
#         )

#     def load_model(self):
#         """Return the initialized LangChain model."""
#         return self.llm

#     def generate(self, prompt: str, schema: BaseModel = None):
#         """
#         Generate a synchronous response.

#         JSON mode is used for structured responses to avoid
#         the function-calling error encountered with Groq.
#         """

#         if schema is not None:

#             # Request JSON output instead of tool/function calling.
#             structured_llm = self.llm.with_structured_output(
#                 schema,
#                 method="json_mode"
#             )

#             return structured_llm.invoke(prompt)

#         # Return normal text when no schema is requested.
#         response = self.llm.invoke(prompt)
#         return response.content

#     async def a_generate(self, prompt: str, schema: BaseModel = None):
#         """Generate an asynchronous text or structured response."""

#         if schema is not None:

#             # Use JSON mode for asynchronous structured responses too.
#             structured_llm = self.llm.with_structured_output(
#                 schema,
#                 method="json_mode"
#             )

#             return await structured_llm.ainvoke(prompt)

#         response = await self.llm.ainvoke(prompt)
#         return response.content

#     def get_model_name(self):
#         """Return the judge model identifier."""
#         return self.model_name


# # Create one reusable judge instance.
# judge = GroqJudge()




import os
import time
import asyncio

from dotenv import load_dotenv
from pydantic import BaseModel

# Disable DeepEval telemetry before importing DeepEval.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

load_dotenv()

from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM


class GroqJudge(DeepEvalBaseLLM):
    """
    Custom DeepEval judge powered by Groq.
    Includes retry handling for API rate limits.
    """

    def __init__(self, model_name="openai/gpt-oss-120b"):

        self.model_name = model_name

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing from .env")

        self.llm = ChatGroq(
            model=self.model_name,
            groq_api_key=api_key,
            temperature=0
        )

        self.max_retries = 4

    def load_model(self):
        return self.llm

    def _is_rate_limit(self, error):
        message = str(error).lower()

        return (
            "429" in message
            or "rate limit" in message
            or "rate_limit" in message
        )

    def generate(self, prompt: str, schema: BaseModel = None):
        """
        Synchronous generation with exponential backoff.
        """

        for attempt in range(self.max_retries):

            try:

                if schema is not None:

                    structured_llm = self.llm.with_structured_output(
                        schema,
                        method="json_mode"
                    )

                    return structured_llm.invoke(prompt)

                response = self.llm.invoke(prompt)

                return response.content

            except Exception as error:

                if not self._is_rate_limit(error):
                    raise

                if attempt == self.max_retries - 1:
                    raise

                wait_time = 15 * (2 ** attempt)

                print(
                    f"Groq rate limit hit. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

    async def a_generate(self, prompt: str, schema: BaseModel = None):
        """
        Asynchronous generation with exponential backoff.
        """

        for attempt in range(self.max_retries):

            try:

                if schema is not None:

                    structured_llm = self.llm.with_structured_output(
                        schema,
                        method="json_mode"
                    )

                    return await structured_llm.ainvoke(prompt)

                response = await self.llm.ainvoke(prompt)

                return response.content

            except Exception as error:

                if not self._is_rate_limit(error):
                    raise

                if attempt == self.max_retries - 1:
                    raise

                wait_time = 15 * (2 ** attempt)

                print(
                    f"Groq rate limit hit. "
                    f"Retrying in {wait_time} seconds..."
                )

                await asyncio.sleep(wait_time)

    def get_model_name(self):
        return self.model_name


# Reusable judge instance.
judge = GroqJudge()
