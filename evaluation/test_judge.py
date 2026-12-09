
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

from judge import judge

# Define a small Pydantic schema to test structured output.
class JudgeTestOutput(BaseModel):
    verdict: str = Field(description="Whether the answer is correct")
    reason: str = Field(description="Short explanation")


# Test normal text generation.
text_response = judge.generate(
    "Reply with exactly: Groq judge connection successful."
)

print("Text response:", text_response)


# Test structured output generation.
structured_response = judge.generate(
    """
    Evaluate this statement:
    An LLM generates text, while an agent can perform actions.

    Return verdict as Correct and provide a short reason.
    """,
    schema=JudgeTestOutput
)

print("\nStructured response:")
print(structured_response)
print("Verdict:", structured_response.verdict)
print("Reason:", structured_response.reason)
