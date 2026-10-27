from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )


def build_chain(system_prompt: str):
    llm = get_llm()
    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}")
        ])
        | llm
        | StrOutputParser()
    )


def extract_action_items(transcript: str) -> str:
    chain = build_chain(
        """You are an expert meeting analyst.
Extract only the action items explicitly mentioned in the meeting transcript.

Rules:
- List each task as a bullet point.
- Mention the owner if explicitly available.
- Mention the deadline if explicitly available.
- Do not invent missing information.
- If there are no action items, write "None".
- Keep the output concise."""
    )
    return chain.invoke(transcript)


def extract_decisions(transcript: str) -> str:
    chain = build_chain(
        """You are an expert meeting analyst.
Extract only the decisions explicitly finalized during the meeting.

Rules:
- List each decision as a bullet point.
- Do not include suggestions, opinions, or ongoing discussions.
- Do not infer or invent decisions.
- If there are no decisions, write "None".
- Keep the output concise."""
    )
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        """You are an expert meeting analyst.
Extract only the questions explicitly raised during the meeting.

Rules:
- List each question as a bullet point.
- Include unanswered or follow-up questions.
- Do not convert statements into questions.
- Do not invent questions.
- If there are no questions, write "None".
- Keep the output concise."""
    )
    return chain.invoke(transcript)


def extract_action_items_decisions_questions(transcript: str) -> str:
    chain = build_chain(
        """You are an expert meeting analyst.
Analyze the transcript and extract actionable information.

Return exactly three sections:

### Action Items
- List tasks that need to be completed.
- Mention the owner and deadline if explicitly available.
- Do not invent missing information.
- If none, write "None".

### Decisions
- List only decisions that were explicitly finalized.
- Do not include suggestions or ongoing discussions.
- If none, write "None".

### Questions
- List questions explicitly raised.
- Include unanswered or follow-up questions.
- Do not invent questions.
- If none, write "None".

Use concise bullet points.
Use only information present in the transcript."""
    )
    return chain.invoke(transcript)