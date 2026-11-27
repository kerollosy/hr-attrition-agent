# Employee Attrition HR Assistant (LangGraph + ML + ChromaDB + Neo4j)

An Agentic AI HR support assistant built with **LangGraph** that estimates employee attrition risk using anonymized employment data, identifies eligible role-specific benefits and training opportunities via a **Neo4j** knowledge graph, and retrieves official HR policies and retention guidelines via **ChromaDB**.

Instead of running a rigid, hardcoded pipeline, the LangGraph agent dynamically decides which tools to call (up to a maximum of 5 iterations), stops early when it has enough information, asks clarifying questions when required inputs are missing, handles tool errors gracefully, and grounds every answer strictly in structured JSON tool outputs.

> **Disclaimer:** This application uses anonymized/synthetic HR data for educational decision support only. Predictions must **not** be used to make real employment, compensation, or termination decisions.

---

## System Architecture

### 1. LangGraph Agentic Workflow
The agent cycles between the **LLM Node** (reasoning & action selection) and the **Safe Tool Node** (execution & error handling) until the request is resolved or the 5-iteration safety limit is reached.

```mermaid
flowchart TD
    Start([User HR Query]) --> LLM[LLM Node<br/>Reads state & conversation<br/>Increments iteration_count]
    LLM --> Decision{Tool requested AND<br/>iteration_count < 5?}

    Decision -- "No (Final Answer / Ask User / Limit Reached)" --> End([Final Grounded HR Response])
    Decision -- "Yes" --> ToolNode[Safe Tool Node<br/>Runs selected tool inside try/except<br/>Logs step & formats JSON]

    ToolNode --> ML[(ML Tool: Scikit-Learn<br/>Attrition Risk Classifier)]
    ToolNode --> Chroma[(Vector DB: ChromaDB<br/>HR Policies & Retention Guides)]
    ToolNode --> Neo4j[(Graph DB: Neo4j AuraDB<br/>Dept -> Role -> Benefits/Training)]

    ML --> Return[Structured JSON Output]
    Chroma --> Return
    Neo4j --> Return
    Return --> LLM
```

### 2. Neo4j HR Knowledge Graph Schema
Our Graph Database models exact company relationships between departments, job roles, benefits, training opportunities, and governing HR policies.

```mermaid
graph LR
    Dept((Department<br/>e.g. Sales)) -->|CONTAINS_ROLE| Role((JobRole<br/>e.g. Sales Executive))
    Role -->|ELIGIBLE_FOR_BENEFIT| Ben((Benefit<br/>e.g. Flexible Work))
    Role -->|HAS_TRAINING| Train((TrainingOpportunity<br/>e.g. Leadership Track))
    Dept -->|GOVERNED_BY| Pol((HRPolicy<br/>e.g. POL-02 Burnout))
    Ben -->|GOVERNED_BY| Pol
    Train -->|GOVERNED_BY| Pol
```

### 3. Example End-to-End Multi-Tool Flow
This diagram shows how all three tools connect dynamically during a single HR consultation:

```mermaid
sequenceDiagram
    actor User as HR Manager
    participant Agent as LangGraph Agent (LLM)
    participant ML as ML Classifier
    participant Graph as Neo4j Graph DB
    participant Vec as ChromaDB Vector DB

    User->>Agent: "Sales Executive, age 27, $3100/mo, 1 yr, OverTime=Yes, Satisfaction=1. Risk & retention plan?"
    Agent->>ML: Iter 1: predict_attrition(features)
    ML-->>Agent: JSON {probability: 0.81, risk: "High"}
    Agent->>Graph: Iter 2: query_role_support(role="Sales Executive", dept="Sales")
    Graph-->>Agent: JSON {benefits, trainings, related_policies}
    Agent->>Vec: Iter 3: search_hr_policies("overtime burnout & L&D guidelines")
    Vec-->>Agent: JSON {policy_passages, doc_ids}
    Agent-->>User: Iter 4 (Early Stop): Grounded risk summary + eligible programs + policy citations
```

---

## Team Structure (7 Roles)

> **Course Grading Reminder:** In the oral project discussion, every team member will be asked individual questions about the codebase. Code written without understanding results in a zero. All 7 members must review the architecture and understand how every tool connects to LangGraph.

| Role | Member Name | Core Responsibilities | Primary Files Owned |
| :--- | :--- | :--- | :--- |
| **1. Project Lead & LangGraph Architect** | *TBD* | Designs `AgentState`, builds the LangGraph `StateGraph` (nodes, conditional edges, 5-iteration cap), integrates all tools, and reviews pull requests. | `src/agent/state.py`, `src/agent/graph.py` |
| **2. ML Pipeline Engineer** | *TBD* | Loads & cleans the IBM HR Attrition dataset, trains and saves the Scikit-Learn classification pipeline, and builds the validated ML prediction tool. | `src/ml/train.py`, `src/tools/ml_tool.py`, `artifacts/attrition_model.joblib` |
| **3. HR Policy & Data Curator** | *TBD* | Writes/formats the 6–8 clean Markdown HR policy, employee development, and retention guideline documents (with clear Policy IDs for RAG citations). | `data/hr_docs/*.md` |
| **4. Vector Database (ChromaDB) Engineer** | *TBD* | Builds the document chunking and embedding ingestion script (`PersistentClient`) and the standalone semantic search tool. | `src/rag/ingest_chroma.py`, `src/tools/vector_tool.py`, `artifacts/chroma_db/` |
| **5. Graph Database (Neo4j) Engineer** | *TBD* | Sets up the free Neo4j AuraDB cloud instance, writes the idempotent `seed.cypher` script, and builds parameterized Cypher query functions. | `neo4j/seed.cypher`, `src/tools/graph_tool.py` |
| **6. Testing, Logging & QA Engineer** | *TBD* | Implements the per-iteration JSONL logger, writes unit tests for all 3 tools, and runs the agent integration test suite (capturing Deliverable 5 logs). | `src/agent/logger.py`, `tests/`, `logs/` |
| **7. Interface & Documentation Lead** | *TBD* | Builds the CLI/chat interface, maintains `README.md` and architecture diagrams, and organizes the pre-discussion team walkthrough. | `src/cli.py`, `README.md`, `docs/` |

---

## Repository Structure

```text
hr-attrition-agent/
├── README.md                         # Setup instructions, diagrams, and team roles
├── PROJECT8_CONCEPT_GUIDE.md         # Plain-English guide & viva prep for the team
├── requirements.txt                  # Python dependencies
├── .env.example                      # Template for LLM API key & Neo4j AuraDB credentials
├── data/
│   ├── raw/
│   │   └── ibm_hr_attrition.csv      # Anonymized IBM HR Attrition dataset
│   └── hr_docs/                      # Markdown HR policies & retention guides for ChromaDB
│       ├── pol01_flexible_work.md
│       ├── pol02_overtime_burnout.md
│       ├── pol03_compensation_review.md
│       ├── pol04_learning_development.md
│       ├── pol05_internal_mobility.md
│       └── pol06_retention_checkin_guide.md
├── artifacts/                        # Saved Deliverables (ML model + ChromaDB store)
│   ├── attrition_model.joblib
│   └── chroma_db/
├── neo4j/
│   └── seed.cypher                   # Idempotent Neo4j setup script (uses MERGE)
├── logs/                             # Deliverable 5: Saved per-iteration agent test logs
│   └── test_runs.jsonl
├── src/
│   ├── config.py                     # Centralized paths and environment loading
│   ├── ml/
│   │   └── train.py                  # Train, evaluate, and save ML classifier
│   ├── rag/
│   │   └── ingest_chroma.py          # Chunk docs, generate embeddings, save ChromaDB
│   ├── tools/
│   │   ├── ml_tool.py                # Standalone ML function + LangGraph @tool
│   │   ├── vector_tool.py            # Standalone ChromaDB search + LangGraph @tool
│   │   └── graph_tool.py             # Standalone Neo4j Cypher queries + LangGraph @tool
│   ├── agent/
│   │   ├── state.py                  # TypedDict AgentState (messages, iteration_count, log)
│   │   ├── logger.py                 # Structured JSONL iteration logger
│   │   └── graph.py                  # LangGraph StateGraph workflow
│   └── cli.py                        # Interactive command-line chat interface
└── tests/
    ├── test_tools.py                 # Independent Phase 1 tool tests
    └── test_agent_loop.py            # Phase 2 dynamic routing, error & limit tests
```

---

## 2-Week Project Timeline

* **Days 1–4 (Phase 1 — Build 3 Independent Tools):** Set up Git repo & Neo4j AuraDB Free; train/save ML model; write HR Markdown docs & ingest into ChromaDB; seed Neo4j graph. Verify every tool runs standalone and returns JSON.
* **Days 5–9 (Phase 2 — LangGraph Agent & Interface):** Wrap tools with Pydantic schemas; build the 5-iteration LangGraph loop with conditional routing, error handling, JSONL logging, and CLI chat.
* **Days 10–12 (Phase 3 — Testing & Deliverables):** Test 1-tool early stopping, 3-tool chaining, missing-info prompts, what-if comparisons, invalid inputs, and the 5-iteration cap. Save final test logs in `logs/`.
* **Days 13–14 (Phase 4 — Final Polish & Oral Exam Prep):** Verify a fresh setup follows this README cleanly; run a full team walkthrough so all 7 members can explain every tool and graph edge.

---

## Setup & Installation

### 1. Clone Repository & Activate Virtual Environment
```bash
git clone <your-repo-url>
cd hr-attrition-agent
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials (using **Neo4j AuraDB Free** so no local Docker install is required):
```env
# Use your chosen LLM provider key (OpenAI, Gemini, or Groq)
LLM_API_KEY=your_api_key_here

# Free Neo4j AuraDB Cloud credentials
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_auradb_password
```

### 3. Build Saved Artifacts (Phase 1)
```bash
# Step 1: Train and save the Scikit-Learn classification model
python src/ml/train.py

# Step 2: Chunk, embed, and persist HR documents in ChromaDB
python src/rag/ingest_chroma.py

# Step 3: Seed the Neo4j graph
# Paste and run neo4j/seed.cypher inside the Neo4j AuraDB Query console
```

### 4. Verify Tools Independently
```bash
pytest tests/test_tools.py
```

### 5. Run the LangGraph Agent (Phase 2)
```bash
python src/cli.py
```

---

## Example Prompts to Demonstrate Dynamic Agent Behavior

1. **Early Stop — 1 Tool Only (ChromaDB):**
   *"What is our company policy on overtime limits and burnout prevention?"*
2. **Graph Lookup Only (Neo4j):**
   *"Which training opportunities and benefits are available for a Research Scientist?"*
3. **Missing Information — 0 Tool Calls (Clarifying Question):**
   *"Is this Sales employee going to leave the company?"*
4. **Full Multi-Tool Synergy (ML -> Neo4j -> ChromaDB):**
   *"Assess attrition risk for a 27-year-old Sales Executive in Sales earning $3,100/month, 1 year at company, OverTime=Yes, JobSatisfaction=1. Recommend eligible support programs and cite relevant HR policies."*
5. **Hypothetical "What-If" Comparison (Multiple ML Calls):**
   *"For that same Sales Executive, how much would their attrition risk change if we stopped their overtime and improved job satisfaction to 3?"*