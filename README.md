# CustomerSupportOptimizationCrew

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![CrewAI](https://img.shields.io/badge/CrewAI-Flow-FF6B35?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PC9zdmc+)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-FF4A00)
![FastAPI](https://img.shields.io/badge/FastAPI-Dashboard-009688?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-green)

A production-grade, multi-agent customer support automation system built with **CrewAI Flow**, featuring sentiment analysis, RAG-powered knowledge retrieval, Human-in-the-Loop (HITL) approval, and an interactive web dashboard.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                  CustomerSupportOptimizationCrew                │
│                        (CrewAI Flow)                            │
│                                                                 │
│  ┌─────────────┐    ┌──────────────────┐    ┌───────────────┐  │
│  │   Ticket    │    │  RAG Specialist   │    │    Ticket     │  │
│  │  Analyzer   │───▶│ KnowledgeBaseAgent│───▶│   Manager    │  │
│  │ (VADER NLP) │    │   (ChromaDB)      │    │  (Zendesk)   │  │
│  └─────────────┘    └──────────────────┘    └───────────────┘  │
│         │                                           │           │
│         ▼                                           ▼           │
│  ┌─────────────┐                         ┌───────────────────┐ │
│  │  Sentiment  │                         │   Draft Response  │ │
│  │  + Urgency  │                         │  + Zendesk Log    │ │
│  └──────┬──────┘                         └───────────────────┘ │
│         │                                                       │
│         ▼                                                       │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              HITL Gate (Router)                         │   │
│  │  Negative Sentiment OR High Urgency → Human Review      │   │
│  │  Otherwise → Auto-approve to Draft                      │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘

Flow Sequence:
[Ticket In] → analyze_ticket → retrieve_from_kb → hitl_gate
                                                       │
                    ┌──────────────────────────────────┤
                    │                                  │
              [Auto-approve]                   [Needs Review]
                    │                                  │
                    ▼                                  ▼
           draft_and_log_response           request_human_approval
                    │                         ├─[Approved]──┘
                    │                         └─[Rejected]─→ escalate
                    ▼
               finalize → [Done]
```

---

## Key Features Demonstrated

| Feature | Implementation |
|---|---|
| **Multi-Agent Collaboration** | 3 specialized CrewAI agents in sequential Flow |
| **Sentiment Analysis** | VADER NLP with urgency keyword detection |
| **RAG Pipeline** | ChromaDB vector DB seeded with FAQ knowledge base |
| **HITL** | Flow router pauses on negative sentiment or high urgency |
| **API Mocking** | Zendesk ticket logging with full JSON payload simulation |
| **Interactive Dashboard** | FastAPI backend + real-time web UI |

---

## Project Structure

```
customer_support_flow/
├── .env.example                    ← Environment variable template
├── requirements.txt
├── knowledge_base/
│   └── faq.txt                     ← Sample FAQ (seeded into ChromaDB)
└── src/
    └── customer_support_flow/
        ├── __init__.py
        ├── main.py                 ← CrewAI Flow definition (entry point)
        ├── dashboard_api.py        ← FastAPI REST API for the dashboard
        ├── crews/
        │   ├── __init__.py
        │   └── support_crew/
        │       ├── support_crew.py ← @CrewBase with 3 agents + 3 tasks
        │       └── config/
        │           ├── agents.yaml
        │           └── tasks.yaml
        └── tools/
            ├── __init__.py
            ├── sentiment_tool.py   ← VADER sentiment analysis tool
            ├── rag_tool.py         ← ChromaDB RAG retrieval tool
            └── zendesk_tool.py     ← Mock Zendesk API tool
```

---

## How to Run

### 1. Clone & install

```bash
git clone https://github.com/yourname/CustomerSupportOptimizationCrew.git
cd customer_support_flow
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the CLI flow (processes 3 sample tickets)

```bash
python src/customer_support_flow/main.py
# or with crewai:
crewai run
```

### 4. Run the interactive dashboard

```bash
uvicorn src.customer_support_flow.dashboard_api:app --reload --port 8080
# Open http://localhost:8080 in your browser
```

### 5. Auto-approve HITL (for non-interactive/CI environments)

```bash
AUTO_APPROVE_HITL=true python src/customer_support_flow/main.py
```

---

## Environment Setup

Create a `.env` file based on `.env.example`:

```env
# Required: LLM provider
OPENAI_API_KEY=sk-...

# Optional: use real Pinecone instead of local ChromaDB
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1-aws
PINECONE_INDEX_NAME=customer-support-kb

# Optional: use real Zendesk instead of mock
ZENDESK_API_KEY=your_zendesk_api_key_here
ZENDESK_SUBDOMAIN=yourcompany
ZENDESK_EMAIL=agent@yourcompany.com

# App settings
AUTO_APPROVE_HITL=false
DASHBOARD_PORT=8080
```

---

## Dashboard API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/tickets` | List all tickets |
| `POST` | `/api/tickets` | Submit and process a new ticket |
| `GET` | `/api/tickets/{id}` | Get ticket details |
| `POST` | `/api/tickets/{id}/hitl` | Submit HITL approve/reject decision |
| `GET` | `/api/stats` | Aggregated analytics |
| `GET` | `/api/knowledge-base/search?q=...` | Search knowledge base |
| `POST` | `/api/demo/load-samples` | Load 5 sample tickets |

---

## Sample Tickets (Demo)

The system ships with 3 hardcoded test tickets covering key scenarios:

| Ticket | Scenario | Expected HITL |
|---|---|---|
| TKT-001 | Angry customer — double billing | Yes (negative + high urgency) |
| TKT-002 | Simple how-to question about 2FA | No (auto-approved) |
| TKT-003 | App crashing before deadline | Yes (high urgency) |

---

## Extending to Production

To connect real services, swap these mocks:

- **Vector DB**: Replace `chromadb` in `rag_tool.py` with the `pinecone` client
- **Ticketing**: Replace mock in `zendesk_tool.py` with `requests.post()` to Zendesk REST API  
- **HITL**: Replace console prompt in `main.py` with a webhook to Slack or a dashboard endpoint
- **LLM**: Swap `openai` for Anthropic, Azure OpenAI, or any LangChain-compatible provider

---

## Built With

- [CrewAI](https://crewai.com) — Multi-agent orchestration framework
- [LangChain](https://langchain.com) — LLM integration layer
- [ChromaDB](https://trychroma.com) — Local vector database for RAG
- [VADER Sentiment](https://github.com/cjhutto/vaderSentiment) — Rule-based sentiment analysis
- [FastAPI](https://fastapi.tiangolo.com) — Dashboard REST API
- [Rich](https://rich.readthedocs.io) — Terminal output formatting

---

*Portfolio project demonstrating enterprise-grade agentic AI architecture.*
