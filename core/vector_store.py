# import os
# from langchain_chroma import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.documents import Document

# CHROMA_DIR="vector_db"
# COLLECTION_NAME="meeting_transcripts" # to save the meeting transcripts in a collection named "meeting_transcripts"

# EMBEDDING_MODEL="all-MiniLM-L6-v2"  # You can change this to any other model from sentence-transformers based on your requirements and system capabilities.

# def get_embeddings():
#     return HuggingFaceEmbeddings(
#         model_name=EMBEDDING_MODEL,
#         model_kwargs={"device": "cuda"}  # Change to "cuda" if you have a GPU available
#     )

# def build_vector_store(transcript:str)->Chroma:
#     print("Building vector store")

#     # Split the transcript into smaller chunks for better embedding and retrieval
#     splitter=RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50,
#     )
#     chunks=splitter.split_text(transcript)

#     docs=[
#         Document(page_content=chunk,metadata={'chunk_index': i}) 
#         for i, chunk in enumerate(chunks)
#     ]

#     embeddings=get_embeddings()
#     vector_store=Chroma.from_documents(
#         documents=docs,
#         embedding=embeddings,
#         persist_directory=CHROMA_DIR, # where to store the vector database
#         collection_name=COLLECTION_NAME   # kaha store krna hai collection ka name
#     )

#     return vector_store


# def load_vector_store()->Chroma:
#     embeddings=get_embeddings()
#     vector_store=Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )
#     return vector_store


# def get_retriever(vector_store:Chroma,k:int=6):
#     return vector_store.as_retriever(
#         search_type='similarity',
#         search_kwargs={"k": k}
#     )




# import os
# import torch

# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# # BM25 keyword-based retrieval.
# from langchain_community.retrievers import BM25Retriever
# from langchain_core.documents import Document
# from langchain_core.runnables import RunnableLambda
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# CHROMA_DIR = "vector_db"
# COLLECTION_NAME = "meeting_transcripts"
# EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# def get_embeddings():
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     print(f"Loading embedding model on {device}...")

#     return HuggingFaceEmbeddings(
#         model_name=EMBEDDING_MODEL,
#         model_kwargs={"device": device}
#     )


# def build_vector_store(
#     transcript: str,
#     meeting_id: str,
#     source: str = "unknown"
# ) -> Chroma:
#     print(f"Building vector store for meeting: {meeting_id}")

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )

#     chunks = splitter.split_text(transcript)

#     docs = [
#         Document(
#             page_content=chunk,
#             metadata={
#                 "meeting_id": meeting_id,
#                 "chunk_index": i,
#                 "source": source
#             }
#         )
#         for i, chunk in enumerate(chunks)
#     ]

#     embeddings = get_embeddings()

#     vector_store = Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )

#     # Remove previous chunks if this meeting is being processed again
#     vector_store.delete(where={"meeting_id": meeting_id})

#     # Deterministic IDs prevent duplicate records for the same meeting
#     ids = [f"{meeting_id}_{i}" for i in range(len(docs))]

#     vector_store.add_documents(
#         documents=docs,
#         ids=ids
#     )

#     print(f"Stored {len(docs)} chunks successfully.")

#     return vector_store


# def load_vector_store() -> Chroma:
#     embeddings = get_embeddings()

#     return Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )


# def get_retriever(
#     vector_store: Chroma,
#     k: int = 5,
#     meeting_id: str | None = None
# ):

# ######################
# # Semantic Search
# ######################
    
#     # search_kwargs = {"k": k}

#     # if meeting_id:
#     #     search_kwargs["filter"] = {
#     #         "meeting_id": meeting_id
#     #     }

#     # return vector_store.as_retriever(
#     #     search_type="similarity",
#     #     search_kwargs=search_kwargs
#     # )

# #####################
# # Hybrid Search
# #####################

#     # Require a meeting ID so retrieval cannot accidentally search
#     # across all meetings.
#     if not meeting_id:
#         raise ValueError("meeting_id is required for isolated retrieval.")


#     # Fetch only th chunks belonging to the active meeting
#     stored_data=vector_store.get(
#         where={"meeting_id":meeting_id},
#         include=["documents","metadatas"]
#     )

#     texts = stored_data.get("documents") or []
#     metadatas = stored_data.get("metadatas") or []

#     if not texts:
#         raise ValueError(
#             f"No transcript chunks found for meeting: {meeting_id}"
#         )

#     # Reconstruct Langchain documents for the BM25 keyword index
#     meeting_docs=[
#         Document(
#             page_content=text,
#             metadata=metadata or {}
#         )
#         for text,metadata in zip(texts,metadatas)
#     ]

#     # Build a keyword retriever using only this meeting's documents
#     bm25_retriever=BM25Retriever.from_documents(meeting_docs)
#     bm25_retriever.k=k*2

#     def hybrid_search(query:str):
#         # 1. Dense retrieval:Semantic similarity search
#         # The metadata filter restricts Chroma to the active meeting

#         dense_docs=vector_store.similarity_search(
#             query,
#             k=k*2,
#             filter={"meeting_id":meeting_id}
#         )

#         #2. Sparse retrieval: exact keyword matching
#         # This BM25 index alredy contains only active meeting documents
#         keyword_docs=bm25_retriever.invoke(query)

#         #3. Reciprocal Rank Fusion(RRF)
#         # Documents appearing near the top in both result lists
#         # revieve stronger combined ranking scores

#                 # Store combined RRF scores and the corresponding documents.
#         rrf_scores = {}
#         document_lookup = {}

#         rank_constant = 60
#         dense_weight = 0.5
#         keyword_weight = 0.5

#         result_lists = [
#             (dense_docs, dense_weight),
#             (keyword_docs, keyword_weight)
#         ]

#         for documents, weight in result_lists:
#             for rank, doc in enumerate(documents, start=1):

#                 # Identify each chunk using its meeting ID and chunk index.
#                 doc_key = (
#                     doc.metadata["meeting_id"],
#                     doc.metadata["chunk_index"]
#                 )

#                 # Add this retriever's contribution to the chunk's score.
#                 rrf_scores[doc_key] = (
#                     rrf_scores.get(doc_key, 0.0)
#                     + weight / (rank_constant + rank)
#                 )

#                 # Keep one document object for each unique chunk.
#                 document_lookup[doc_key] = doc

#         # Sort chunk IDs by their combined RRF scores.
#         ranked_keys = sorted(
#             rrf_scores,
#             key=lambda key: rrf_scores[key],
#             reverse=True
#         )

#         # Select the final top-k documents.
#         final_docs = [
#             document_lookup[key]
#             for key in ranked_keys[:k]
#         ]

#         print(
#             f"Hybrid retrieval: dense={len(dense_docs)}, "
#             f"BM25={len(keyword_docs)}, final={len(final_docs)}"
#         )

#         return final_docs

#     # Wrap the search function as a LangChain Runnable.
#     return RunnableLambda(hybrid_search)
                    





############################
# Contexualized chunking
############################

# import os
# import time
# import torch

# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.retrievers import BM25Retriever
# from langchain_core.documents import Document
# from langchain_core.runnables import RunnableLambda
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# from core.contextualizer import Contextualizer


# CHROMA_DIR = "vector_db"
# COLLECTION_NAME = "meeting_transcripts"
# EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# # Wait between contextualization API calls.
# CONTEXTUALIZATION_DELAY = 3


# def get_embeddings():

#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     print(f"Loading embedding model on {device}...")

#     return HuggingFaceEmbeddings(
#         model_name=EMBEDDING_MODEL,
#         model_kwargs={"device": device}
#     )


# def build_vector_store(
#     transcript: str,
#     meeting_id: str,
#     source: str = "unknown"
# ) -> Chroma:

#     print(f"Building vector store for meeting: {meeting_id}")

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )

#     chunks = splitter.split_text(transcript)

#     if not chunks:
#         raise ValueError("Transcript produced no chunks.")

#     # Initialize contextualizer once per meeting.
#     contextualizer = Contextualizer()

#     docs = []

#     print(f"Generating context for {len(chunks)} chunks...")

#     for index, chunk in enumerate(chunks):

#         print(f"Contextualizing chunk {index + 1}/{len(chunks)}")

#         generated_context = contextualizer.generate_context(
#             transcript=transcript,
#             chunk=chunk
#         )

#         # Store enriched text for semantic and keyword retrieval.
#         contextualized_content = (
#             generated_context + "\n\n" + chunk
#         )

#         docs.append(
#             Document(
#                 page_content=contextualized_content,
#                 metadata={
#                     "meeting_id": meeting_id,
#                     "chunk_index": index,
#                     "source": source,
#                     "context": generated_context,
#                     "original_chunk": chunk
#                 }
#             )
#         )

#         # Avoid sending requests too rapidly.
#         if index < len(chunks) - 1:
#             time.sleep(CONTEXTUALIZATION_DELAY)

#     embeddings = get_embeddings()

#     vector_store = Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )

#     # Replace existing chunks for this meeting.
#     vector_store.delete(
#         where={"meeting_id": meeting_id}
#     )

#     ids = [
#         f"{meeting_id}_{index}"
#         for index in range(len(docs))
#     ]

#     vector_store.add_documents(
#         documents=docs,
#         ids=ids
#     )

#     print(
#         f"Stored {len(docs)} contextualized chunks "
#         f"for meeting {meeting_id}."
#     )

#     return vector_store


# def load_vector_store() -> Chroma:

#     embeddings = get_embeddings()

#     return Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )


# def get_retriever(
#     vector_store: Chroma,
#     k: int = 5,
#     meeting_id: str | None = None
# ):

#     if not meeting_id:
#         raise ValueError(
#             "meeting_id is required for isolated retrieval."
#         )

#     # Fetch only the active meeting's contextualized chunks.
#     stored_data = vector_store.get(
#         where={"meeting_id": meeting_id},
#         include=["documents", "metadatas"]
#     )

#     texts = stored_data.get("documents") or []
#     metadatas = stored_data.get("metadatas") or []

#     if not texts:
#         raise ValueError(
#             f"No transcript chunks found for meeting: {meeting_id}"
#         )

#     # BM25 indexes contextualized text.
#     meeting_docs = [
#         Document(
#             page_content=text,
#             metadata=metadata or {}
#         )
#         for text, metadata in zip(texts, metadatas)
#     ]

#     bm25_retriever = BM25Retriever.from_documents(
#         meeting_docs
#     )

#     bm25_retriever.k = k * 2

#     def hybrid_search(query: str):

#         # 1. Dense semantic retrieval.
#         dense_docs = vector_store.similarity_search(
#             query,
#             k=k * 2,
#             filter={"meeting_id": meeting_id}
#         )

#         # 2. BM25 keyword retrieval.
#         keyword_docs = bm25_retriever.invoke(query)

#         # 3. Reciprocal Rank Fusion.
#         rrf_scores = {}
#         document_lookup = {}

#         rank_constant = 60
#         dense_weight = 0.5
#         keyword_weight = 0.5

#         result_lists = [
#             (dense_docs, dense_weight),
#             (keyword_docs, keyword_weight)
#         ]

#         for documents, weight in result_lists:

#             for rank, doc in enumerate(documents, start=1):

#                 doc_key = (
#                     doc.metadata["meeting_id"],
#                     doc.metadata["chunk_index"]
#                 )

#                 rrf_scores[doc_key] = (
#                     rrf_scores.get(doc_key, 0.0)
#                     + weight / (rank_constant + rank)
#                 )

#                 document_lookup[doc_key] = doc

#         ranked_keys = sorted(
#             rrf_scores,
#             key=lambda key: rrf_scores[key],
#             reverse=True
#         )

#         contextualized_results = [
#             document_lookup[key]
#             for key in ranked_keys[:k]
#         ]

#         # 4. Return ORIGINAL transcript chunks to the LLM.
#         final_docs = []

#         for doc in contextualized_results:

#             original_chunk = doc.metadata.get(
#                 "original_chunk",
#                 doc.page_content
#             )

#             final_docs.append(
#                 Document(
#                     page_content=original_chunk,
#                     metadata=doc.metadata
#                 )
#             )

#         print(
#             f"Contextual hybrid retrieval: "
#             f"dense={len(dense_docs)}, "
#             f"BM25={len(keyword_docs)}, "
#             f"final={len(final_docs)}"
#         )

#         return final_docs

#     return RunnableLambda(hybrid_search)








# import time
# import torch

# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.retrievers import BM25Retriever
# from langchain_core.documents import Document
# from langchain_core.runnables import RunnableLambda
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# from core.contextualizer import Contextualizer
# from core.reranker import CrossEncoderReranker


# CHROMA_DIR = "vector_db"
# COLLECTION_NAME = "meeting_transcripts"
# EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# CONTEXTUALIZATION_DELAY = 3

# # Retrieve 15 candidates before reranking to final 5.
# RERANK_CANDIDATES = 15


# def get_embeddings():

#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     print(f"Loading embedding model on {device}...")

#     return HuggingFaceEmbeddings(
#         model_name=EMBEDDING_MODEL,
#         model_kwargs={"device": device}
#     )


# def build_vector_store(
#     transcript: str,
#     meeting_id: str,
#     source: str = "unknown"
# ) -> Chroma:

#     print(f"Building vector store for meeting: {meeting_id}")

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )

#     chunks = splitter.split_text(transcript)

#     if not chunks:
#         raise ValueError("Transcript produced no chunks.")

#     contextualizer = Contextualizer()
#     docs = []

#     print(f"Generating context for {len(chunks)} chunks...")

#     for index, chunk in enumerate(chunks):

#         print(f"Contextualizing chunk {index + 1}/{len(chunks)}")

#         generated_context = contextualizer.generate_context(
#             transcript=transcript,
#             chunk=chunk
#         )

#         contextualized_content = (
#             generated_context + "\n\n" + chunk
#         )

#         docs.append(
#             Document(
#                 page_content=contextualized_content,
#                 metadata={
#                     "meeting_id": meeting_id,
#                     "chunk_index": index,
#                     "source": source,
#                     "context": generated_context,
#                     "original_chunk": chunk
#                 }
#             )
#         )

#         if index < len(chunks) - 1:
#             time.sleep(CONTEXTUALIZATION_DELAY)

#     embeddings = get_embeddings()

#     vector_store = Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )

#     vector_store.delete(
#         where={"meeting_id": meeting_id}
#     )

#     ids = [
#         f"{meeting_id}_{index}"
#         for index in range(len(docs))
#     ]

#     vector_store.add_documents(
#         documents=docs,
#         ids=ids
#     )

#     print(
#         f"Stored {len(docs)} contextualized chunks "
#         f"for meeting {meeting_id}."
#     )

#     return vector_store


# def load_vector_store() -> Chroma:

#     embeddings = get_embeddings()

#     return Chroma(
#         persist_directory=CHROMA_DIR,
#         embedding_function=embeddings,
#         collection_name=COLLECTION_NAME
#     )


# def get_retriever(
#     vector_store: Chroma,
#     k: int = 5,
#     meeting_id: str | None = None
# ):

#     if not meeting_id:
#         raise ValueError(
#             "meeting_id is required for isolated retrieval."
#         )

#     candidate_k = max(k * 3, RERANK_CANDIDATES)

#     # Load only the active meeting's contextualized chunks.
#     stored_data = vector_store.get(
#         where={"meeting_id": meeting_id},
#         include=["documents", "metadatas"]
#     )

#     texts = stored_data.get("documents") or []
#     metadatas = stored_data.get("metadatas") or []

#     if not texts:
#         raise ValueError(
#             f"No transcript chunks found for meeting: {meeting_id}"
#         )

#     meeting_docs = [
#         Document(
#             page_content=text,
#             metadata=metadata or {}
#         )
#         for text, metadata in zip(texts, metadatas)
#     ]

#     bm25_retriever = BM25Retriever.from_documents(
#         meeting_docs
#     )

#     bm25_retriever.k = candidate_k

#     # Initialize reranker once per retriever, not per query.
#     reranker = CrossEncoderReranker()

#     def hybrid_search(query: str):

#         # 1. Dense retrieval.
#         dense_docs = vector_store.similarity_search(
#             query,
#             k=candidate_k,
#             filter={"meeting_id": meeting_id}
#         )

#         # 2. BM25 retrieval.
#         keyword_docs = bm25_retriever.invoke(query)

#         # 3. Reciprocal Rank Fusion.
#         rrf_scores = {}
#         document_lookup = {}

#         rank_constant = 60
#         dense_weight = 0.5
#         keyword_weight = 0.5

#         result_lists = [
#             (dense_docs, dense_weight),
#             (keyword_docs, keyword_weight)
#         ]

#         for documents, weight in result_lists:

#             for rank, doc in enumerate(documents, start=1):

#                 doc_key = (
#                     doc.metadata["meeting_id"],
#                     doc.metadata["chunk_index"]
#                 )

#                 rrf_scores[doc_key] = (
#                     rrf_scores.get(doc_key, 0.0)
#                     + weight / (rank_constant + rank)
#                 )

#                 document_lookup[doc_key] = doc

#         ranked_keys = sorted(
#             rrf_scores,
#             key=lambda key: rrf_scores[key],
#             reverse=True
#         )

#         # 4. Take top 15 RRF candidates.
#         candidates = [
#             document_lookup[key]
#             for key in ranked_keys[:candidate_k]
#         ]

#         # 5. Cross-encoder reranking.
#         reranked_docs = reranker.rerank(
#             query=query,
#             documents=candidates,
#             top_k=k
#         )

#         # 6. Return original transcript chunks to the LLM.
#         final_docs = []

#         for doc in reranked_docs:

#             original_chunk = doc.metadata.get(
#                 "original_chunk",
#                 doc.page_content
#             )

#             final_docs.append(
#                 Document(
#                     page_content=original_chunk,
#                     metadata=doc.metadata
#                 )
#             )

#         print(
#             f"Retrieval: dense={len(dense_docs)}, "
#             f"BM25={len(keyword_docs)}, "
#             f"RRF candidates={len(candidates)}, "
#             f"reranked final={len(final_docs)}"
#         )

#         return final_docs

#     return RunnableLambda(hybrid_search)





import time
import torch

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.contextualizer import Contextualizer
from core.reranker import CrossEncoderReranker


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcripts"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CONTEXTUALIZATION_DELAY = 3
RERANK_CANDIDATES = 15


# ---------------------------------------------------------
# TIMESTAMP UTILITIES
# ---------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    """
    Convert seconds into HH:MM:SS format.

    Example:
        155 seconds -> 00:02:35
    """

    seconds = max(0, int(seconds))

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"


def build_timestamped_transcript(transcript_segments: list):
    """
    Build transcript text while tracking the character positions
    and timestamps of every Whisper segment.

    Character positions allow us to map RAG chunks back
    to their original audio timestamps.
    """

    text_parts = []
    segment_positions = []

    current_position = 0

    for segment in transcript_segments:

        segment_text = segment["text"].strip()

        if not segment_text:
            continue

        # Add a separator between transcript segments.
        if text_parts:
            current_position += 1

        start_char = current_position
        end_char = start_char + len(segment_text)

        text_parts.append(segment_text)

        segment_positions.append({
            "start_char": start_char,
            "end_char": end_char,
            "start_time": float(segment["start"]),
            "end_time": float(segment["end"])
        })

        current_position = end_char

    complete_transcript = " ".join(text_parts)

    return complete_transcript, segment_positions


def get_chunk_timestamps(
    chunk_start: int,
    chunk_end: int,
    segment_positions: list
):
    """
    Find all Whisper segments overlapping a RAG chunk.

    Returns the earliest start time and latest end time
    among those segments.
    """

    overlapping_segments = [
        segment
        for segment in segment_positions
        if (
            segment["start_char"] < chunk_end
            and segment["end_char"] > chunk_start
        )
    ]

    if not overlapping_segments:
        return None, None

    start_time = min(
        segment["start_time"]
        for segment in overlapping_segments
    )

    end_time = max(
        segment["end_time"]
        for segment in overlapping_segments
    )

    return start_time, end_time


# ---------------------------------------------------------
# EMBEDDINGS
# ---------------------------------------------------------

def get_embeddings():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading embedding model on {device}...")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device}
    )


# ---------------------------------------------------------
# BUILD VECTOR STORE
# ---------------------------------------------------------

def build_vector_store(
    transcript: str,
    meeting_id: str,
    source: str = "unknown",
    transcript_segments: list = None
) -> Chroma:

    print(f"Building vector store for meeting: {meeting_id}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True
    )

    segment_positions = []

    # Build transcript from Whisper segments when available.
    if transcript_segments:

        timestamped_transcript, segment_positions = (
            build_timestamped_transcript(transcript_segments)
        )

        # Use the segment-derived text as the canonical transcript
        # for chunking so character positions remain aligned.
        transcript_for_chunking = timestamped_transcript

    else:

        # Fallback for older transcripts without timestamps.
        transcript_for_chunking = transcript

    # Split transcript into documents while preserving character offsets.
    chunks = splitter.create_documents(
        [transcript_for_chunking]
    )

    if not chunks:
        raise ValueError("Transcript produced no chunks.")

    contextualizer = Contextualizer()
    docs = []

    # Generate contextual descriptions for every transcript chunk.
    for index, chunk_doc in enumerate(chunks):

        chunk = chunk_doc.page_content
        chunk_start = chunk_doc.metadata.get("start_index", -1)

        print(f"Contextualizing chunk {index + 1}/{len(chunks)}")

        generated_context = contextualizer.generate_context(
            transcript=transcript_for_chunking,
            chunk=chunk
        )

        contextualized_content = (
            generated_context + "\n\n" + chunk
        )

        # Base metadata shared by every chunk.
        metadata = {
            "meeting_id": meeting_id,
            "chunk_index": index,
            "source": source,
            "context": generated_context,
            "original_chunk": chunk
        }

        # Attach original recording timestamps when available.
        if segment_positions and chunk_start >= 0:

            chunk_end = chunk_start + len(chunk)

            start_time, end_time = get_chunk_timestamps(
                chunk_start=chunk_start,
                chunk_end=chunk_end,
                segment_positions=segment_positions
            )

            if start_time is not None and end_time is not None:

                metadata.update({
                    "start_time": float(start_time),
                    "end_time": float(end_time),
                    "start_timestamp": format_timestamp(start_time),
                    "end_timestamp": format_timestamp(end_time)
                })

        docs.append(
            Document(
                page_content=contextualized_content,
                metadata=metadata
            )
        )

        if index < len(chunks) - 1:
            time.sleep(CONTEXTUALIZATION_DELAY)

    embeddings = get_embeddings()

    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    # Replace only the existing chunks of this meeting.
    vector_store.delete(
        where={"meeting_id": meeting_id}
    )

    ids = [
        f"{meeting_id}_{index}"
        for index in range(len(docs))
    ]

    vector_store.add_documents(
        documents=docs,
        ids=ids
    )

    timestamped_count = sum(
        1 for doc in docs
        if "start_time" in doc.metadata
    )

    print(
        f"Stored {len(docs)} chunks for {meeting_id}. "
        f"Timestamped chunks: {timestamped_count}"
    )

    return vector_store


# ---------------------------------------------------------
# LOAD EXISTING VECTOR STORE
# ---------------------------------------------------------

def load_vector_store() -> Chroma:

    embeddings = get_embeddings()

    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )


# ---------------------------------------------------------
# RETRIEVER
# ---------------------------------------------------------

def get_retriever(
    vector_store: Chroma,
    k: int = 5,
    meeting_id: str | None = None,
    use_reranker: bool = True
):

    if not meeting_id:
        raise ValueError("meeting_id is required.")

    candidate_k = (
        max(k * 3, RERANK_CANDIDATES)
        if use_reranker
        else k
    )

    # Load only chunks belonging to the active meeting.
    stored_data = vector_store.get(
        where={"meeting_id": meeting_id},
        include=["documents", "metadatas"]
    )

    texts = stored_data.get("documents") or []
    metadatas = stored_data.get("metadatas") or []

    if not texts:
        raise ValueError(
            f"No transcript chunks found for {meeting_id}"
        )

    meeting_docs = [
        Document(
            page_content=text,
            metadata=metadata or {}
        )
        for text, metadata in zip(texts, metadatas)
    ]

    # Build BM25 over this meeting's chunks only.
    bm25_retriever = BM25Retriever.from_documents(
        meeting_docs
    )

    bm25_retriever.k = candidate_k

    reranker = (
        CrossEncoderReranker()
        if use_reranker
        else None
    )

    def hybrid_search(query: str):

        # 1. Dense retrieval.
        dense_docs = vector_store.similarity_search(
            query,
            k=candidate_k,
            filter={"meeting_id": meeting_id}
        )

        # 2. Sparse retrieval using BM25.
        keyword_docs = bm25_retriever.invoke(query)

        # 3. Reciprocal Rank Fusion.
        rrf_scores = {}
        document_lookup = {}

        rank_constant = 60
        dense_weight = 0.5
        keyword_weight = 0.5

        result_lists = [
            (dense_docs, dense_weight),
            (keyword_docs, keyword_weight)
        ]

        for documents, weight in result_lists:

            for rank, doc in enumerate(documents, start=1):

                doc_key = (
                    doc.metadata["meeting_id"],
                    doc.metadata["chunk_index"]
                )

                rrf_scores[doc_key] = (
                    rrf_scores.get(doc_key, 0.0)
                    + weight / (rank_constant + rank)
                )

                document_lookup[doc_key] = doc

        ranked_keys = sorted(
            rrf_scores,
            key=lambda key: rrf_scores[key],
            reverse=True
        )

        candidates = [
            document_lookup[key]
            for key in ranked_keys[:candidate_k]
        ]

        # 4. Cross-Encoder reranking.
        if use_reranker:

            final_candidates = reranker.rerank(
                query=query,
                documents=candidates,
                top_k=k
            )

        else:

            final_candidates = candidates[:k]

        # 5. Return original transcript text with its metadata.
        # Timestamp metadata is retained for source citations.
        final_docs = []

        for doc in final_candidates:

            original_chunk = doc.metadata.get(
                "original_chunk",
                doc.page_content
            )

            final_docs.append(
                Document(
                    page_content=original_chunk,
                    metadata=doc.metadata.copy()
                )
            )

        print(
            f"Retrieval: dense={len(dense_docs)}, "
            f"BM25={len(keyword_docs)}, "
            f"RRF candidates={len(candidates)}, "
            f"reranking={'ON' if use_reranker else 'OFF'}, "
            f"final={len(final_docs)}"
        )

        return final_docs

    return RunnableLambda(hybrid_search)
