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

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from core.vector_store import (
    get_retriever,
    load_vector_store,
    build_vector_store
)


def get_llm():
    """
    Initialize the Groq-hosted LLM.

    Temperature 0.2 keeps responses relatively consistent,
    which is useful for meeting analysis and RAG evaluation.
    """
    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )


def format_docs(docs):
    """
    Convert retrieved LangChain Document objects into text.

    The LLM receives the combined text as its context.
    """
    return "\n\n".join([doc.page_content for doc in docs])


def create_rag_chain(retriever):
    """
    Create the Retrieval-Augmented Generation pipeline.

    Flow:
    Question -> Retriever -> Context formatting
    -> Prompt -> LLM -> Final answer
    """

    llm = get_llm()

    # System prompt restricts answers to the current meeting context.
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are ConvoInsight, an AI meeting assistant.

Answer the user's question ONLY using the retrieved meeting context.

Rules:
- Use only information from the current meeting context.
- Do not use outside knowledge.
- Do not make assumptions.
- Do not invent information.
- If the answer is unavailable, say:
  "I couldn't find that information in the meeting."
- Keep your answer concise and direct.

Retrieved meeting context:
{context}"""
        ),
        ("human", "{question}")
    ])

    # LCEL pipeline: retrieve context and pass the original question
    # independently into the prompt.
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


def build_rag_components(
    transcript: str,
    meeting_id: str,
    source: str = "unknown"
):
    """
    Build all components required by the RAG pipeline.

    Returns:
        rag_chain: Generates the final answer.
        retriever: Retrieves actual Document objects.

    Keeping the retriever accessible allows us to evaluate
    retrieval quality independently from generation quality.
    """

    # Step 1: Create/update the meeting-specific vector store.
    vector_store = build_vector_store(
        transcript=transcript,
        meeting_id=meeting_id,
        source=source
    )

    # Step 2: Create a retriever restricted to this meeting.
    retriever = get_retriever(
        vector_store,
        k=5,
        meeting_id=meeting_id
    )

    # Step 3: Build the generation chain using that retriever.
    rag_chain = create_rag_chain(retriever)

    # Return both components for application and evaluation use.
    return rag_chain, retriever


def build_rag_chain(
    transcript: str,
    meeting_id: str,
    source: str = "unknown"
):
    """
    Preserve the existing application interface.

    Existing code expects this function to return only the RAG chain.
    Therefore, we keep that behaviour unchanged.
    """

    rag_chain, _ = build_rag_components(
        transcript=transcript,
        meeting_id=meeting_id,
        source=source
    )

    return rag_chain


def load_rag_chain(meeting_id: str):
    """
    Load an existing meeting-specific vector store
    and create its RAG chain.
    """

    vector_store = load_vector_store()

    # Apply meeting ID filtering to prevent cross-meeting retrieval.
    retriever = get_retriever(
        vector_store,
        k=5,
        meeting_id=meeting_id
    )

    return create_rag_chain(retriever)


def ask_question(rag_chain, question: str):
    """
    Existing application function for generating answers.

    Kept unchanged so the Streamlit application continues
    using the same interface.
    """

    print(f"Question: {question}")

    answer = rag_chain.invoke(question)

    print(f"Answer: {answer}")

    return answer
