
import logging
import os

import torch
from dotenv import load_dotenv
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_classic.globals import set_verbose
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Configure logging and limit CPU thread usage.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

torch.set_num_threads(1)

set_verbose(False)
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Use a multilingual embedding model to support English queries
# against Portuguese legal documents.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Configure the language model.
LLM_MODEL = "openai/gpt-oss-120b"


class LegalRAGEngine:
    """Retrieval-augmented generation engine for Brazilian traffic legislation."""

    def __init__(self, pdf_path: str = None):
        self.pdf_path = pdf_path
        self.chain = None

        if not GROQ_API_KEY:
            raise ValueError(
                "The GROQ_API_KEY environment variable is not configured."
            )

        if self.pdf_path:
            self._setup_rag()

    def _setup_rag(self):
        """Load legal documents, create embeddings, and initialize the RAG chain."""

        if not os.path.isfile(self.pdf_path):
            raise FileNotFoundError(
                f"The legal document was not found: {self.pdf_path}"
            )

        logger.info("Loading the Brazilian Traffic Code PDF.")

        loader = PyPDFLoader(self.pdf_path)
        documents = loader.load()

        if not documents:
            raise ValueError("The legal document contains no readable pages.")

        # Split the document into overlapping chunks.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )

        splits = text_splitter.split_documents(documents)

        if not splits:
            raise ValueError("No text chunks were generated from the PDF.")

        logger.info("Generated %s document chunks.", len(splits))

        # Generate multilingual embeddings for cross-language retrieval.
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Build the vector database from the extracted document chunks.
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        # Initialize the Groq language model.
        llm = ChatGroq(
            model=LLM_MODEL,
            temperature=0.2,
            api_key=GROQ_API_KEY,
        )

        # Instruct the model to answer exclusively in English,
        # even when the question or retrieved documents are in Portuguese.
        system_prompt = (
            "You are a legal assistant specialized exclusively in the "
            "Brazilian Traffic Code (Código de Trânsito Brasileiro - CTB). "
            "Your task is to answer questions in clear, natural, and "
            "professional English, even when the retrieved legal documents "
            "are written in Portuguese. "
            "Always use the retrieved context as the primary source of "
            "information. "
            "Do not invent laws, articles, penalties, deadlines, or legal "
            "interpretations. "
            "When possible, identify the applicable CTB article and explain "
            "its meaning in English. "
            "Preserve original Brazilian legal terminology when necessary, "
            "providing an English explanation in parentheses. "
            "If the retrieved documents do not contain enough information, "
            "clearly state that you cannot determine the answer from the "
            "available documents. "
            "Do not answer questions unrelated to Brazilian traffic "
            "legislation. "
            "Always respond in English.\n\n"
            "Retrieved legal context:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        question_answer_chain = create_stuff_documents_chain(
            llm,
            prompt,
        )

        self.chain = create_retrieval_chain(
            retriever,
            question_answer_chain,
        )

        logger.info("The legal RAG engine was initialized successfully.")

    def query(self, question: str):
        """Retrieve relevant legal documents and generate an English answer."""

        if not self.chain:
            raise RuntimeError("The legal RAG engine has not been initialized.")

        response = self.chain.invoke({"input": question})

        raw_documents = response.get("context", [])
        source_documents = []

        for document in raw_documents:
            source_documents.append({
                "page_content": getattr(
                    document,
                    "page_content",
                    str(document),
                ),
                "metadata": getattr(document, "metadata", {}),
            })

        return {
            "answer": response.get("answer", ""),
            "source_documents": source_documents,
        }
