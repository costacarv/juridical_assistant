# MLOps: Legal Assistant with RAG and Monitoring (SRE)

This project demonstrates the complete lifecycle of an AI application based on LLMs, combining concepts from **AI Engineering, DevOps, and Site Reliability Engineering (SRE)**.

The system is a Legal Assistant for traffic-related matters, based on the Brazilian Traffic Code (CTB), designed for high availability, ease of deployment, and comprehensive monitoring.

---

## 🏛️ Project Architecture

The ecosystem is divided into three main pillars:

### 1. The Core (Artificial Intelligence & Data)
*   **Application:** An API developed using `FastAPI` (Python).
*   **AI Pipeline:** Integration with `LangChain` for LLM orchestration and the implementation of a **RAG** ​​(Retrieval-Augmented Generation) architecture.
*   **Use Case:** The assistant receives legal inquiries, retrieves relevant context from a vector database (e.g., laws, case law), and generates accurate responses, thereby mitigating hallucinations.

### 2. The Pipeline (DevOps Engineering & CI/CD)
*   **Containerization:** The entire application runs in `Docker`, ensuring that the development environment is identical to the production environment.
*   **CI/CD:** A pipeline structured using `GitHub Actions`. Every new commit to the `main` branch triggers automated testing routines and the build process for the API's Docker image.
*   **Infrastructure:** Prepared for cloud orchestration (e.g., deployment on AWS EC2 instances or a Kubernetes cluster). ### 3. Observability (Site Reliability Engineering - SRE)
*   **Metrics (Prometheus):** The API exports real-time metrics on the health of the AI ​​system, such as the total request count (`legal_queries_total`) and LLM/RAG latency (`legal_query_latency_seconds`).
*   **Dashboards (Grafana):** A visual dashboard for continuous monitoring. It allows you to track whether AI response times fall within expected SLAs (Service Level Agreements) and detect bottlenecks in the integration with the vector database or the OpenAI API.

---

## 🚀 How to Run Locally

You can run the entire ecosystem (API + Prometheus + Grafana) locally using Docker Compose.

```bash
# Clone the repository
git clone https://github.com/YOUR-USERNAME/mlops-legal-assistant.git
cd mlops-legal-assistant

# Spin up the containers
docker-compose up --build
```

**Available Services:**
*   API (FastAPI): `http://localhost:8000/docs` (Swagger UI for testing the assistant)
*   Exposed metrics: `http://localhost:8000/metrics`
*   Prometheus: `http://localhost:9090`
*   Grafana: `http://localhost:3000`

---

## 🤝 Why this project?
This repository was created to demonstrate that AI development does not end when a script works in a Jupyter Notebook. It encompasses the ability to deploy language models into production in a sustainable, automated (DevOps), and reliable (SRE) manner.