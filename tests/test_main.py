
import os
from unittest.mock import patch

from fastapi.testclient import TestClient


# Configure test credentials before importing the application.
os.environ["API_KEY"] = "test_key_for_ci"
os.environ.setdefault("GROQ_API_KEY", "test_groq_key")

# Mock the RAG engine before importing the application.
# This prevents the actual embedding model from being loaded.
with patch("api.rag_engine.LegalRAGEngine"):
    from api.main import app


client = TestClient(app)


def test_health_check():
    """Ensure that the health check endpoint returns HTTP 200."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@patch("api.main.rag.query")
def test_ask_question_mocked(mock_rag_query):
    """Test the /ask endpoint without making external Groq API calls."""

    mock_rag_query.return_value = (
        "Simulated answer for the unit test."
    )

    question = (
        "What is the maximum speed limit on urban roads in Brazil?"
    )

    response = client.post(
        "/ask",
        json={"question": question},
        headers={"X-API-Key": "test_key_for_ci"},
    )

    assert response.status_code == 200
    assert response.json()["query"] == question
    assert (
        response.json()["answer"]
        == "Simulated answer for the unit test."
    )


@patch("api.main.rag.query")
def test_ask_endpoint_failure(mock_rag_query):
    """Ensure that internal RAG errors return HTTP 500."""

    mock_rag_query.side_effect = Exception(
        "Groq API failure"
    )

    payload = {
        "question": (
            "What are the penalties for traffic violations under the CTB?"
        )
    }

    response = client.post(
        "/ask",
        json=payload,
        headers={"X-API-Key": "test_key_for_ci"},
    )

    assert response.status_code == 500
    assert (
        "internal error" in response.json()["detail"].lower()
    )
