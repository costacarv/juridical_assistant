
import logging
import os

import requests
import streamlit as st


# Configure logging for SRE and DevOps monitoring.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Configure the Streamlit page.
st.set_page_config(
    page_title="Brazilian Traffic Law Assistant",
    page_icon="⚖️",
    layout="centered",
)

st.title("⚖️ Brazilian Traffic Law Assistant")
st.subheader(
    "Intelligent consultations based on RAG, "
    "with SRE monitoring and observability."
)


# Load API configuration from environment variables.
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")

REQUEST_TIMEOUT = 60


# Initialize the conversation history.
if "messages" not in st.session_state:
    st.session_state.messages = []


def display_sources(sources):
    """Display the legal document excerpts retrieved by the RAG engine."""

    if not sources:
        return

    with st.expander("📚 View retrieved Brazilian Traffic Code excerpts"):
        for index, document in enumerate(sources, 1):
            metadata = document.get("metadata") or {}
            page = metadata.get("page", "N/A")

            st.write(f"**Excerpt {index} (Page {page}):**")
            st.info(document.get("page_content", ""))


def display_message(message):
    """Render a conversation message and its associated source documents."""

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            display_sources(message["sources"])


def send_question(question):
    """Send a question to the FastAPI backend and process its response."""

    if not API_KEY:
        logger.error("The API_KEY environment variable is not configured.")

        error_message = (
            "The application is not properly configured. "
            "Please contact the administrator."
        )

        st.error(f"⚠️ {error_message}")
        return

    with st.chat_message("assistant"):
        with st.spinner(
            "Searching Brazilian traffic legislation and generating an answer..."
        ):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    headers={"X-API-Key": API_KEY},
                    timeout=REQUEST_TIMEOUT,
                )

                if response.status_code == 200:
                    data = response.json()

                    answer = data.get(
                        "answer",
                        "The API returned no answer.",
                    )

                    if isinstance(answer, dict):
                        answer = answer.get("answer", str(answer))

                    sources = data.get("source_documents", [])

                    st.markdown(answer)
                    display_sources(sources)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                elif response.status_code == 400:
                    guardrail_message = response.json().get(
                        "detail",
                        "Please submit a question related to Brazilian traffic legislation.",
                    )

                    st.warning(f"⚖️ {guardrail_message}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"⚖️ {guardrail_message}",
                    })

                elif response.status_code in (401, 403):
                    logger.critical(
                        "Frontend-to-API authentication failed. "
                        "The X-API-Key may be invalid."
                    )

                    st.error(
                        "⚠️ Authorization failed while accessing the service. "
                        "Please contact the administrator."
                    )

                else:
                    logger.error(
                        "API request failed with HTTP %s: %s",
                        response.status_code,
                        response.text,
                    )

                    st.error(
                        "⚠️ A temporary error occurred while processing "
                        "your request. Please try again."
                    )

            except requests.exceptions.ConnectionError:
                logger.exception(
                    "Unable to connect to the API at %s.",
                    API_URL,
                )

                st.error(
                    "⚠️ The AI service is temporarily unavailable "
                    "or still initializing. Please try again shortly."
                )

            except requests.exceptions.Timeout:
                logger.warning(
                    "The API request exceeded the %s-second timeout.",
                    REQUEST_TIMEOUT,
                )

                st.error(
                    "⏱️ Your request took longer than expected. "
                    "Please try asking again."
                )

            except requests.exceptions.RequestException:
                logger.exception("An HTTP request error occurred.")

                st.error(
                    "⚠️ Unable to communicate with the server at this time."
                )

            except ValueError:
                logger.exception("The API returned an invalid JSON response.")

                st.error(
                    "⚠️ The server returned an invalid response. "
                    "Please try again later."
                )


# Display the existing conversation history.
for chat_message in st.session_state.messages:
    display_message(chat_message)


# Handle new user questions.
if prompt := st.chat_input(
    "Ask a question about the Brazilian Traffic Code..."
):
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    send_question(prompt)
