
import os
from unittest.mock import MagicMock, patch

import pytest


# Configure the environment before importing the RAG module.
os.environ.setdefault("GROQ_API_KEY", "test_groq_key")

from api.rag_engine import LegalRAGEngine


def test_rag_engine_init_and_query(tmp_path):
    """Test RAG engine initialization and query execution using mocks."""

    # Create a temporary PDF placeholder so the file validation succeeds.
    pdf_path = tmp_path / "ctb.pdf"
    pdf_path.write_bytes(b"mock PDF content")

    with (
        patch("api.rag_engine.PyPDFLoader") as mock_loader,
        patch(
            "api.rag_engine.RecursiveCharacterTextSplitter"
        ) as mock_splitter,
        patch(
            "api.rag_engine.HuggingFaceEmbeddings"
        ) as mock_embeddings,
        patch("api.rag_engine.Chroma") as mock_chroma,
        patch("api.rag_engine.ChatGroq") as mock_groq,
        patch(
            "api.rag_engine.create_stuff_documents_chain"
        ) as mock_document_chain,
        patch(
            "api.rag_engine.create_retrieval_chain"
        ) as mock_retrieval_chain,
    ):

        # Simulate PDF loading.
        mock_loader.return_value.load.return_value = [
            MagicMock(page_content="Brazilian Traffic Code content")
        ]

        # Simulate document splitting.
        mock_splitter.return_value.split_documents.return_value = [
            MagicMock(page_content="Traffic legislation excerpt")
        ]

        # Simulate the vector database and retriever.
        mock_vectorstore = MagicMock()
        mock_retriever = MagicMock()

        mock_chroma.from_documents.return_value = mock_vectorstore
        mock_vectorstore.as_retriever.return_value = mock_retriever

        # Simulate the RAG chain.
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {
            "answer": "Simulated legal answer in English.",
            "context": [],
        }

        mock_document_chain.return_value = MagicMock()
        mock_retrieval_chain.return_value = mock_chain

        # Initialize the RAG engine.
        engine = LegalRAGEngine(pdf_path=str(pdf_path))

        assert engine.chain is mock_chain

        # Execute a query in English.
        question = (
            "What is the speed limit under the Brazilian Traffic Code?"
        )

        result = engine.query(question)

        assert result["answer"] == (
            "Simulated legal answer in English."
        )
        assert result["source_documents"] == []

        mock_chain.invoke.assert_called_once_with(
            {"input": question}
        )

        # Verify that the multilingual embedding model is configured.
        mock_embeddings.assert_called_once_with(
            model_name=(
                "sentence-transformers/"
                "paraphrase-multilingual-MiniLM-L12-v2"
            ),
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Verify that the language model was initialized.
        mock_groq.assert_called_once()


def test_rag_engine_missing_pdf(tmp_path):
    """Ensure that initialization fails when the PDF file does not exist."""

    missing_pdf = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        LegalRAGEngine(pdf_path=str(missing_pdf))


def test_rag_engine_missing_api_key(monkeypatch, tmp_path):
    """Ensure that initialization fails when the Groq API key is missing."""

    monkeypatch.setattr(
        "api.rag_engine.GROQ_API_KEY",
        None,
    )

    pdf_path = tmp_path / "ctb.pdf"
    pdf_path.write_bytes(b"mock PDF content")

    with pytest.raises(
        ValueError,
        match="GROQ_API_KEY",
    ):
        LegalRAGEngine(pdf_path=str(pdf_path))
