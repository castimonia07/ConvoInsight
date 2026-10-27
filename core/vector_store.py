import os
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR="vector_db"
COLLECTION_NAME="meeting_transcripts" # to save the meeting transcripts in a collection named "meeting_transcripts"

EMBEDDING_MODEL="all-MiniLM-L6-v2"  # You can change this to any other model from sentence-transformers based on your requirements and system capabilities.

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"}  # Change to "cuda" if you have a GPU available
    )

def build_vector_store(transcript:str)->Chroma:
    print("Building vector store")

    # Split the transcript into smaller chunks for better embedding and retrieval
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks=splitter.split_text(transcript)

    docs=[
        Document(page_content=chunk,metadata={'chunk_index': i}) 
        for i, chunk in enumerate(chunks)
    ]

    embeddings=get_embeddings()
    vector_store=Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR, # where to store the vector database
        collection_name=COLLECTION_NAME   # kaha store krna hai collection ka name
    )

    return vector_store


def load_vector_store()->Chroma:
    embeddings=get_embeddings()
    vector_store=Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    return vector_store


def get_retriever(vector_store:Chroma,k:int=6):
    return vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={"k": k}
    )



