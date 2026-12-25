
import logging
import os
import time

import prometheus_client as prom
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

from .rag_engine import LegalRAGEngine
from .security import validate_traffic_guardrail, verify_api_key


# Resolve the project root directory and the Brazilian Traffic Code PDF path.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(BASE_DIR, "files", "ctb.pdf")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Legal Assistant MLOps API")


# Add security headers to HTTP responses.
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["X-Frame-Options"] = "DENY"
    return response


# Initialize the retrieval-augmented generation engine.
rag = LegalRAGEngine(pdf_path=PDF_PATH)


# Define custom Prometheus metrics.
REQUEST_COUNT = prom.Counter(
    "legal_queries_total",
    "Total number of legal queries processed",
)

LATENCY = prom.Histogram(
    "legal_query_latency_seconds",
    "Response time for RAG queries",
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0],
)

ERROR_COUNT = prom.Counter(
    "legal_query_errors_total",
    "Total number of failed legal queries",
)


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health_check():
    """Return the API health status."""
    return {"status": "healthy"}


@app.post("/ask", dependencies=[Depends(verify_api_key)])
def ask_question(request: QueryRequest):
    """Validate and process a legal question through the RAG pipeline."""

    # Validate the question before consuming LLM tokens.
    validated_question = validate_traffic_guardrail(request.question)

    REQUEST_COUNT.inc()
    start_time = time.time()

    try:
        # Execute the RAG pipeline using the validated question.
        raw_result = rag.query(validated_question)

        # Handle the possible response formats returned by LangChain.
        if isinstance(raw_result, dict):
            answer_text = (
                raw_result.get("answer")
                or raw_result.get("result")
                or str(raw_result)
            )
            sources = (
                raw_result.get("context")
                or raw_result.get("source_documents")
                or []
            )
        else:
            answer_text = str(raw_result)
            sources = []

        # Convert retrieved documents into JSON-serializable objects.
        formatted_sources = []

        for doc in sources:
            if hasattr(doc, "page_content"):
                formatted_sources.append({
                    "page_content": doc.page_content,
                    "metadata": getattr(doc, "metadata", {}),
                })
            elif isinstance(doc, dict):
                formatted_sources.append(doc)

        # Record the query processing time.
        LATENCY.observe(time.time() - start_time)

        return {
            "query": validated_question,
            "answer": answer_text,
            "source_documents": formatted_sources,
        }

    except HTTPException:
        raise

    except Exception as error:
        ERROR_COUNT.inc()

        logger.error(
            "An internal error occurred while processing the RAG query: %s",
            error,
            exc_info=True,
        )

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while querying the legal knowledge base. Please try again.",
        )


# Expose default and custom Prometheus metrics at the /metrics endpoint.
Instrumentator().instrument(app).expose(app)
