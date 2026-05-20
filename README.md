# Dwelleo AI Support Assistant

An AI-powered customer support assistant built for **Dwelleo**, a real estate listings platform in the KSA and UAE. This application answers user questions based on a local knowledge base (RAG) and facilitates automated support ticket creation for user issues.

---

## 🛠️ Setup & Installation

### Prerequisites
*   Python 3.10+
*   Google Gemini API Key

### 1. Environment Setup
Clone the repository and set up a Python virtual environment:
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file in the project root folder (see [.env.example](.env.example)):
```env
GEMINI_API_KEY=your_gemini_api_key_here
MODEL_NAME=gemini-2.0-flash
CHROMA_PATH=data/chroma
TOP_K=5
```

### 3. Running the Application
Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```
The server will start at `http://127.0.0.1:8000`. You can test endpoints via the interactive OpenAPI docs at `http://127.0.0.1:8000/docs`.

---

## 🏗️ Architecture Overview

The system is designed with a decoupled architecture to minimize latency, eliminate LLM API costs for non-generative tasks, and maintain deterministic safety:

```mermaid
graph TD
    User[Client / User] -->|POST /chat| API[FastAPI Endpoint]
    API -->|Route Message| Router{Deterministic Router}
    
    Router -->|Support Intent / Active Flow| SessionMgr[Session Manager]
    Router -->|Greeting / Help| Clarify[Clarification Responder]
    Router -->|General Query| RAG[RAG Pipeline]

    SessionMgr -->|Multi-turn Collection| TicketTool[Create Ticket Tool]
    TicketTool -->|Persist Ticket| JSONStore[(data/tickets.json)]
    
    RAG -->|Local Embeddings| Chroma[(ChromaDB Vector Index)]
    Chroma -->|Retrieve Context| DistanceCheck{Distance Threshold Check}
    
    DistanceCheck -->|Within Threshold| Gemini[Gemini API]
    DistanceCheck -->|Outside Threshold| Fallback[Out-of-Scope Fallback]
```

### Component Breakdown
*   **API Layer ([app/main.py](app/main.py))**: FastAPI application exposing `/health` and `/chat` endpoints. Indexes the knowledge base at startup during the lifespan context.
*   **Deterministic Router ([app/agent.py](app/agent.py))**: Evaluates incoming queries using fast keyword and pattern matching to route messages to RAG, ticket creation, or greetings.
*   **Session Manager ([app/agent.py](app/agent.py))**: Tracks multi-turn states for creating tickets, enabling interactive data collection (issue description, email, name).
*   **RAG Engine ([app/rag.py](app/rag.py))**: Parses documents, generates embeddings locally using `sentence-transformers`, searches ChromaDB, and performs grounded generation via the Google Gemini API.
*   **Ticket Tool ([app/tools.py](app/tools.py))**: Validates inputs via Pydantic and stores confirmed tickets inside [data/tickets.json](data/tickets.json).

---

## 🧠 Key Decisions

1.  **Deterministic Routing vs. Agentic LLM Routing**: 
    *   *Decision*: Standard support queries ("open ticket", "support", "billing issue") are routed using compiled keywords and regex matching rather than prompting an LLM.
    *   *Why*: Ensures **0ms routing overhead**, **100% predictability** (crucial for support escalation), and **zero API costs** for routing calls.
2.  **Local Embeddings (`all-MiniLM-L6-v2`)**:
    *   *Decision*: Semantic vectors are computed locally using `sentence-transformers` instead of calling cloud APIs.
    *   *Why*: Reduces external latency, eliminates embedding costs, and handles chunk indexing offline.
3.  **Lightweight Recursive Text Splitter**:
    *   *Decision*: Implemented a custom recursive character text splitter in [app/text_splitter.py](app/text_splitter.py) instead of installing heavy frameworks like LangChain or LlamaIndex.
    *   *Why*: Keeps dependencies lightweight, startup times minimal, and avoids third-party library maintenance issues.

---

## ⚠️ Known Limitations

1.  **Ephemeral Session State**: Conversational states for ticket collection are stored in-memory. Restarting the backend clears any active ticket drafting.
2.  **No RAG Chat Memory**: The RAG search handles queries independently. It does not carry context from previous messages for conversational follow-ups.
3.  **Local File Ticket Persistence**: Tickets are written to a local JSON file. This is fine for single-instance, but prone to lock contentions under heavy write concurrency.

---

## 🔮 What I'd Do with More Time

1.  **Distributed Session Management**: Migrate the session store to **Redis** to allow multi-instance load balancing.
2.  **Database Persistence**: Save tickets to a SQL database (e.g. PostgreSQL) via SQLAlchemy ORM instead of local files.
3.  **Conversational RAG Memory**: Integrate a sliding window conversational buffer that summarizes previous messages to enable multi-turn RAG search.
4.  **Asynchronous Vector Index Updates**: Offload document chunking and indexing to background tasks (FastAPI background tasks or Celery) so server startup is not blocked by knowledge base indexing.
5.  **Structured Logging & Tracing**: Implement a structured JSON logger (e.g. using `structlog`) to aggregate API execution details, RAG retrieval scores, ticket creation states, and Gemini model latencies into centralized APM tools.
