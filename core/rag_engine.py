# import os
# # from langchain.chat_models import ChatMistralAI
# from langchain_mistralai import ChatMistralAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.runnables import RunnablePassthrough, RunnableLambda
# from langchain_core.output_parsers import StrOutputParser
# from core.vector_store import get_retriever, load_vector_store,build_vector_store
# from core.transcriber import transcribe_all
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_groq import ChatGroq

# def get_llm():
#     return ChatGroq(
#         model="openai/gpt-oss-120b",
#         groq_api_key=os.getenv("GROQ_API_KEY"),
#         temperature=0.2
#     )


# # def get_llm():
# #     return ChatMistralAI(
# #         model="mistral-small-latest",
# #         mistral_api_key=os.getenv("MISTRAL_API_KEY"),
# #         temperature=0.2,
# #     )


# def format_docs(docs):
#     return "\n\n".join([doc.page_content for doc in docs])


# def build_rag_chain(transcipt:str):
#     vector_store=build_vector_store(transcipt)

#     retriever=get_retriever(vector_store,k=5)

#     llm=get_llm()

#     prompt_template = ChatPromptTemplate.from_messages([
#         (
#             "system",
#             """You are ConvoInsight, an AI meeting assistant.

#         Answer the user's question ONLY using the retrieved meeting context.

#         Rules:
#         - Use only information from the current meeting/video context.
#         - Do not use outside knowledge.
#         - Do not make assumptions.
#         - Do not invent information.
#         - If the answer is not available in the context, say:
#         "I couldn't find that information in the meeting."
#         - Keep the answer concise and direct.

#         Retrieved meeting context:
#         {context}"""
#             ),
#             ("human", "{question}")
#     ])


#     #full LCEL Rag pipeline

#     rag_chain=(
#         {"context": retriever | RunnableLambda(format_docs), 
#         "question": RunnablePassthrough()
#         }|
#         prompt_template|llm|StrOutputParser()
#     )

#     return rag_chain


# def load_rag_chain():
#     vector_store=load_vector_store()

#     retriever=get_retriever(vector_store,k=5)

#     llm=get_llm()

#     prompt_template = ChatPromptTemplate.from_messages(
#         [
#             (
#                 "system",
#                 """You are an expert meeting analyst.

#                 You will be provided with:
#                 1. A meeting transcript.
#                 2. Relevant context retrieved from the vector store.

#                 Your task is to answer the user's question using only the provided transcript and context.

#                 Rules:
#                 - Use only the information available in the transcript and context.
#                 - Do not invent or assume information.
#                 - If the answer is not present in the transcript or context, respond with "I don't know."
#                 - Keep your answer concise and to the point.

#                 Relevant context:
#                 {context}"""
#             ),
#             ("human","{question}")
#         ]
#     )

#     rag_chain=(
#         {"context": retriever | RunnableLambda(format_docs),
#         "question": RunnablePassthrough()
#         }|
#         prompt_template|llm|StrOutputParser()
#     )

#     return rag_chain

# def ask_question(rag_chain, question: str):
#     print(f"Question: {question}")
#     answer = rag_chain.invoke(question)
#     print(f"Answer: {answer}")
#     return answer







import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever,
)

load_dotenv()


# --------------------------------------------------
# 1. LLM CONFIGURATION
# --------------------------------------------------

GROQ_MODEL = "openai/gpt-oss-120b"

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.2,
)


# --------------------------------------------------
# 2. FORMAT RETRIEVED DOCUMENTS WITH TIMESTAMPS
# --------------------------------------------------

def format_docs(docs):
    """
    Format retrieved chunks and attach their timestamp citations.

    Each chunk should contain:
        start_timestamp
        end_timestamp

    These fields are added during vector-store creation.
    """

    formatted_docs = []

    for doc in docs:
        metadata = doc.metadata or {}

        start_time = metadata.get("start_timestamp")
        end_time = metadata.get("end_timestamp")

        if start_time and end_time:
            citation = f"[{start_time}–{end_time}]"
        else:
            citation = "[Timestamp unavailable]"

        formatted_docs.append(
            f"{citation}\n{doc.page_content}"
        )

    return "\n\n".join(formatted_docs)


# --------------------------------------------------
# 3. CREATE RAG CHAIN
# --------------------------------------------------

def create_rag_chain(retriever):
    """
    Create a RAG pipeline:

    User Question
        ↓
    Hybrid Retriever
        ↓
    Cross-Encoder Reranking (inside retriever)
        ↓
    Retrieved Chunks + Timestamp Metadata
        ↓
    LLM
        ↓
    Answer with Timestamp Citations
    """

    system_prompt = """
You are ConvoInsight, an AI meeting and video intelligence assistant.

Your task is to answer questions using ONLY the retrieved meeting
transcript context.

STRICT RULES:

1. Use only the information available in the retrieved context.
2. Every factual claim must include a timestamp citation.
3. Copy timestamp citations EXACTLY as they appear in the context.
4. Use this citation format:
   [HH:MM:SS–HH:MM:SS]
5. Never invent, estimate, or modify timestamps.
6. If a retrieved chunk has no timestamp, explicitly state that
   the timestamp is unavailable.
7. Do not invent speakers, events, decisions, or action items.
8. If the answer is not available in the context, respond:
   "I could not find this information in the meeting."
9. Keep answers clear, relevant, and concise.
10. When multiple retrieved chunks support the answer, cite each
    relevant timestamp.

Retrieved meeting context:

{context}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])

    # Retrieve relevant chunks and format them with timestamps.
    retrieval_chain = (
        retriever
        | RunnableLambda(format_docs)
    )

    # Complete RAG pipeline.
    rag_chain = (
        {
            "context": retrieval_chain,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# --------------------------------------------------
# 4. BUILD RAG COMPONENTS
# --------------------------------------------------

def build_rag_components(
    transcript: str,
    meeting_id: str,
    source: str = "unknown",
    transcript_segments: list = None,
):
    """
    Build the vector store and RAG chain for a new meeting.

    transcript_segments are passed to the vector store so that
    each transcript chunk can be mapped to its original timestamp.
    """

    vector_store = build_vector_store(
        transcript=transcript,
        meeting_id=meeting_id,
        source=source,
        transcript_segments=transcript_segments,
    )

    retriever = get_retriever(
        vector_store=vector_store,
        k=5,
        meeting_id=meeting_id,
    )

    rag_chain = create_rag_chain(retriever)

    return rag_chain, retriever


# --------------------------------------------------
# 5. BUILD RAG CHAIN FOR A NEW MEETING
# --------------------------------------------------

def build_rag_chain(
    transcript: str,
    meeting_id: str,
    source: str = "unknown",
    transcript_segments: list = None,
):
    """
    Build and return the RAG chain for a newly processed meeting.

    Returns:
        rag_chain
    """

    rag_chain, _ = build_rag_components(
        transcript=transcript,
        meeting_id=meeting_id,
        source=source,
        transcript_segments=transcript_segments,
    )

    return rag_chain


# --------------------------------------------------
# 6. LOAD EXISTING RAG CHAIN
# --------------------------------------------------

def load_rag_chain(meeting_id: str):
    """
    Load an existing Chroma vector store and create a retriever
    restricted to the requested meeting_id.
    """

    vector_store = load_vector_store()

    retriever = get_retriever(
        vector_store=vector_store,
        k=5,
        meeting_id=meeting_id,
    )

    return create_rag_chain(retriever)


# --------------------------------------------------
# 7. ASK QUESTION
# --------------------------------------------------

def ask_question(rag_chain, question: str):
    """
    Send a question through the RAG chain and return the answer.
    """

    if not question or not question.strip():
        return "Please enter a valid question."

    try:
        answer = rag_chain.invoke(question)
        return answer

    except Exception as e:
        print(f"RAG query error: {e}")
        return "An error occurred while processing your question."
