
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    Cross-Encoder based document reranker.

    It evaluates query-document pairs jointly and assigns
    a relevance score to each candidate document.
    """

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu"
    ):
        # Load the pretrained model once when the reranker is created.
        self.model = CrossEncoder(
            model_name,
            device=device
        )

    def rerank(self, query, documents, top_k=5):
        """
        Reorder candidate documents using Cross-Encoder scores.

        Args:
            query: User's question.
            documents: Candidate LangChain Documents.
            top_k: Number of final documents to return.

        Returns:
            Top-k documents ordered by relevance.
        """

        if not documents:
            return []

        # Pair the same query with every candidate document.
        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        # Get raw relevance logits from the model.
        # These scores are not probabilities.
        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        # Attach scores to documents and sort highest first.
        ranked = sorted(
            zip(documents, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        final_documents = []

        for doc, score in ranked[:top_k]:

            # Preserve existing metadata and store the reranker score.
            doc.metadata["rerank_score"] = float(score)

            final_documents.append(doc)

        return final_documents
