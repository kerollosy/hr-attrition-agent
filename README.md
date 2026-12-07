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

    User->>Agent: "Sales Executive in Sales, $3100/mo, 2 yrs at company, 2 yrs since promotion, OverTime=Yes, JobSatisfaction=1, WorkLifeBalance=1. Risk & retention plan?"
    Agent->>ML: Iter 1: predict_attrition_tool(features)
    ML-->>Agent: JSON {status: "ok", attrition_probability: 0.81, risk_level: "High"}
    Agent->>Graph: Iter 2: query_role_support_tool(job_role="Sales Executive", department="Sales")
    Graph-->>Agent: JSON {status: "ok", benefits: [...], trainings: [...], related_policies: [...]}
    Agent->>Vec: Iter 3: search_hr_policies_tool(query="overtime burnout & L&D guidelines")
    Vec-->>Agent: JSON {status: "ok", results: [...]}
    Agent-->>User: Iter 4 (Early Stop): Grounded risk summary + eligible programs + policy citations
```

### 4. ML Attrition Model & Tool
- **Model Pipeline (`src/ml/train_model.py`):** Scikit-Learn `Pipeline` combining a `ColumnTransformer` (`StandardScaler` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categorical features) with `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`. Trained on `data/raw/ibm_hr_attrition.csv` using an 80/20 stratified train/test split and serialized to `artifacts/attrition_model.joblib`.
- **Required Input Features (8 total, validated via Pydantic `AttritionInput` in `src/tools/ml_tool.py`):**
  - `OverTime`: `"Yes"` | `"No"`
  - `JobRole`: `"Sales Executive"`, `"Research Scientist"`, `"Laboratory Technician"`, `"Manufacturing Director"`, `"Healthcare Representative"`, `"Manager"`, `"Sales Representative"`, `"Research Director"`, `"Human Resources"`
  - `Department`: `"Sales"`, `"Research & Development"`, `"Human Resources"`
  - `JobSatisfaction`: integer `1`–`4`
  - `WorkLifeBalance`: integer `1`–`4`
  - `MonthlyIncome`: float `> 0` (USD)
  - `YearsAtCompany`: integer `0`–`50`
  - `YearsSinceLastPromotion`: integer `0`–`50` (validated `<= YearsAtCompany`)
- **Risk Tiers (`_categorize_risk`):** `Low` (`< 0.35`), `Medium` (`0.35–0.64`), `High` (`>= 0.65`).
- **Tool Interface:** Plain Python function `predict_attrition_raw(features: dict)` for direct testing and LangChain/LangGraph `@tool` wrapper `predict_attrition_tool`, returning structured JSON with `status: "ok"` (`attrition_probability`, `attrition_percentage`, `risk_level`, `inputs_used`, `disclaimer`) or `status: "error"` (`validation_error`, `model_unavailable`, `prediction_failed`).

### 5. Vector Database & HR Policy Search Tool
- **HR Policy Corpus (`data/hr_docs/`):** Six structured Markdown documents (`POL-01` through `POL-06`) covering flexible work, overtime & burnout limits, compensation review & pay equity, learning & development budgets, internal mobility, and manager stay-interview guidelines.
- **Ingestion & Chunking (`src/rag/ingest_chroma.py`):** Splits each document by `##` section headers (`DEFAULT_CHUNK_SIZE=800`, `DEFAULT_CHUNK_OVERLAP=120`) with document/section context headers and persists them into a local ChromaDB `PersistentClient` (`artifacts/chroma_db/`, collection `hr_policies`, cosine similarity space) using ChromaDB's local ONNX `all-MiniLM-L6-v2` `DefaultEmbeddingFunction` (no external API keys required).
- **Validated Search Parameters (`PolicySearchInput` in `src/tools/vector_tool.py`):**
  - `query`: non-empty search string (`2`–`500` chars)
  - `top_k`: integer `1`–`10` (default `3`)
  - `policy_id`: optional filter (`"POL-01"` through `"POL-06"`, case-normalized)
- **Tool Interface:** Plain Python function `search_hr_policies_raw` and LangChain/LangGraph `@tool` wrapper `search_hr_policies_tool`, returning structured JSON with `status: "ok"` (ranked `results` with `policy_id`, `doc_title`, `section`, `relevance_score`, `passage`) or `status: "error"` (`validation_error`, `vector_db_unavailable`, `search_failed`).

### 6. Knowledge Graph & Role Support Tool (Neo4j)
- **Local Docker Setup & Idempotent Seed (`docker-compose.yml`, `neo4j/seed.cypher`, `src/graph/seed_neo4j.py`):** Runs `neo4j:5-community` locally via Docker Compose (`7474` Browser, `7687` Bolt) or connects to Neo4j AuraDB Free via `.env`. The idempotent Cypher seed uses uniqueness constraints and `MERGE` statements to populate **3 `Department`** nodes, **9 `JobRole`** nodes (matching the exact `(Department, JobRole)` pairs in `ibm_hr_attrition.csv`), **8 `Benefit`** nodes (`BEN-01`–`BEN-08`), **6 `TrainingOpportunity`** nodes (`TRN-01`–`TRN-06`), and **6 `HRPolicy`** nodes (`POL-01`–`POL-06`).
- **Validated Query Parameters (`RoleSupportInput` in `src/tools/graph_tool.py`):**
  - `job_role`: optional exact company role title (`"Sales Executive"`, `"Research Scientist"`, `"Laboratory Technician"`, `"Manufacturing Director"`, `"Healthcare Representative"`, `"Manager"`, `"Sales Representative"`, `"Research Director"`, `"Human Resources"`)
  - `department`: optional department (`"Sales"`, `"Research & Development"`, `"Human Resources"`) — at least one of `job_role` or `department` is required
  - `include_policies`: boolean (default `True`) to include governing `HRPolicy` nodes
- **Tool Interface:** Parameterized Cypher queries exposed via `query_role_support_raw` and `@tool` wrapper `query_role_support_tool`, returning structured JSON with `status: "ok"` (deduplicated, sorted `departments`/`roles`, `benefits`, `trainings`, and `related_policies`) or `status: "error"` (`validation_error`, `not_found`, `graph_db_unavailable`, `query_failed`).

### 7. LangGraph Agent Loop, Logging & Interfaces
- **Graph & State (`src/agent/state.py`, `src/agent/graph.py`):** Defines `AgentState` (`messages`, `iteration_count`, `log`) and compiles a `StateGraph` cycling between `llm_node` and `safe_tool_node` up to `MAX_AGENT_ITERATIONS = 5`. Stops early when no tools are needed, handles unknown/crashing tools without crashing, strips prior-turn `ToolMessage`s and dangling `tool_calls` on multi-turn chats, supports live step streaming via `on_step`, and on iteration 5 synthesizes gathered findings without calling more tools.
- **Multi-Provider LLM Config (`src/config.py`):** Loads `LLM_API_KEY` (or provider-specific keys) from `.env` and auto-configures **OpenAI**, **Google Gemini**, **Groq**, **HuggingFace Inference Router**, custom OpenAI-compatible endpoints, or local **Ollama**.
- **Per-Iteration Logging (`src/agent/logger.py`, `logs/test_runs.jsonl`):** Records every LLM decision and tool execution (`tool_name`, `tool_args`, `tool_status`, `error_type`, `tool_output`, `duration_ms`) plus a `run_summary` line in JSONL format.
- **Rich AI CLI (`src/cli.py`):** OpenCode-style terminal interface powered by `rich` with Markdown table/bold rendering, live tool execution status, slash commands (`/help`, `/trace`, `/clear`, `/exit`), and single-query flags (`-q`, `--trace`).
- **Streamlit Web Chat GUI (`src/app.py`):** Browser chat UI (`st.chat_message`, live `st.status` tool trace, collapsible JSON expander, and one-click sidebar demo prompts).

---

## Team Structure (7 Roles)

> **Course Grading Reminder:** In the oral project discussion, every team member will be asked individual questions about the codebase. Code written without understanding results in a zero. All 7 members must review the architecture and understand how every tool connects to LangGraph.

| Role | Member Name | Core Responsibilities | Primary Files Owned |
| :--- | :--- | :--- | :--- |
| **1. Project Lead & LangGraph Architect** | *TBD* | Designs `AgentState`, builds the LangGraph `StateGraph` (nodes, conditional edges, 5-iteration cap), integrates all tools, and reviews pull requests. | `src/agent/state.py`, `src/agent/graph.py` |
| **2. ML Pipeline Engineer** | *TBD* | Loads & cleans the IBM HR Attrition dataset, trains and saves the Scikit-Learn classification pipeline, and builds the validated ML prediction tool & tests. | `src/ml/train_model.py`, `src/tools/ml_tool.py`, `tests/test_ml_tool.py`, `artifacts/attrition_model.joblib` |
| **3. HR Policy & Data Curator** | *TBD* | Writes/formats the 6–8 clean Markdown HR policy, employee development, and retention guideline documents (with clear Policy IDs for RAG citations). | `data/hr_docs/*.md` |
| **4. Vector Database (ChromaDB) Engineer** | *TBD* | Builds the document chunking and embedding ingestion script (`PersistentClient`) and the standalone semantic search tool & tests. | `src/rag/ingest_chroma.py`, `src/tools/vector_tool.py`, `tests/test_vector_tool.py`, `artifacts/chroma_db/` |
| **5. Graph Database (Neo4j) Engineer** | *TBD* | Sets up local Docker Neo4j / AuraDB, writes the idempotent `seed.cypher` & Python seeder, and builds parameterized Cypher query tools & tests. | `docker-compose.yml`, `neo4j/seed.cypher`, `src/graph/seed_neo4j.py`, `src/tools/graph_tool.py`, `tests/test_graph_tool.py` |
| **6. Testing, Logging & QA Engineer** | *TBD* | Implements the per-iteration JSONL logger, writes unit tests for all 3 tools, and runs the agent integration test suite (capturing Deliverable 5 logs). | `src/agent/logger.py`, `tests/`, `logs/` |
| **7. Interface & Documentation Lead** | *TBD* | Builds the Rich CLI & Streamlit chat interfaces, maintains `README.md` and architecture diagrams, and organizes the pre-discussion team walkthrough. | `src/cli.py`, `src/app.py`, `README.md` |

---

## Repository Structure

```text
hr-attrition-agent/
├── README.md                         # Setup instructions, diagrams, and team roles
├── pyproject.toml                    # Project metadata, Python >=3.11 & dependencies (uv)
├── uv.lock                           # Locked dependency versions
├── docker-compose.yml                # Local Neo4j 5 Community container setup
├── .env.example                      # Template for Neo4j credentials & LLM API key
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
│   └── chroma_db/                    # Local persisted ChromaDB vector store (gitignored)
├── neo4j/
│   └── seed.cypher                   # Idempotent Neo4j setup script (uses MERGE)
├── logs/                             # Deliverable 5: Saved per-iteration agent test logs
│   └── test_runs.jsonl
├── src/
│   ├── config.py                     # Centralized paths and multi-provider LLM configuration
│   ├── graph/
│   │   └── seed_neo4j.py             # Python runner to execute neo4j/seed.cypher
│   ├── ml/
│   │   └── train_model.py            # Train, evaluate, and save ML classifier
│   ├── rag/
│   │   └── ingest_chroma.py          # Chunk docs, generate local embeddings, save ChromaDB
│   ├── tools/
│   │   ├── ml_tool.py                # Standalone ML function + LangGraph @tool
│   │   ├── vector_tool.py            # Standalone ChromaDB search + LangGraph @tool
│   │   └── graph_tool.py             # Standalone Neo4j Cypher queries + LangGraph @tool
│   ├── agent/
│   │   ├── __init__.py               # Public agent exports
│   │   ├── state.py                  # TypedDict AgentState (messages, iteration_count, log)
│   │   ├── logger.py                 # Structured JSONL iteration & tool-output logger
│   │   └── graph.py                  # LangGraph StateGraph workflow
│   ├── cli.py                        # Rich AI command-line chat interface
│   └── app.py                        # Streamlit web chat GUI
└── tests/
    ├── test_ml_tool.py               # ML prediction tool unit & validation tests
    ├── test_vector_tool.py           # ChromaDB ingestion & policy search tool tests
    ├── test_graph_tool.py            # Neo4j graph tool unit & live integration tests
    └── test_agent_loop.py            # Phase 2 dynamic routing, error, logging & cap tests
```

---

## 2-Week Project Timeline

* **Days 1–4 (Phase 1 — Build 3 Independent Tools):** Set up Git repo & Neo4j AuraDB Free; train/save ML model; write HR Markdown docs & ingest into ChromaDB; seed Neo4j graph. Verify every tool runs standalone and returns JSON.
* **Days 5–9 (Phase 2 — LangGraph Agent & Interface):** Wrap tools with Pydantic schemas; build the 5-iteration LangGraph loop with conditional routing, error handling, JSONL logging, and CLI chat.
* **Days 10–12 (Phase 3 — Testing & Deliverables):** Test 1-tool early stopping, 3-tool chaining, missing-info prompts, what-if comparisons, invalid inputs, and the 5-iteration cap. Save final test logs in `logs/`.
* **Days 13–14 (Phase 4 — Final Polish & Oral Exam Prep):** Verify a fresh setup follows this README cleanly; run a full team walkthrough so all 7 members can explain every tool and graph edge.

---

## Setup & Installation

### 1. Clone Repository & Sync Environment (`uv`)
Requires **Python `>= 3.11`** and [`uv`](https://docs.astral.sh/uv/).
```bash
git clone <your-repo-url>
cd hr-attrition-agent

# Creates .venv and installs locked runtime & dev dependencies (including pytest)
uv sync
```

### 2. Configure Environment Variables & Start Local Neo4j
Copy `.env.example` to `.env` (`.env` is already gitignored). Set `LLM_API_KEY` (supports OpenAI, Gemini, Groq, HuggingFace Router, or local Ollama via `LLM_PROVIDER=ollama`), and keep the local Docker Neo4j defaults (or swap in **Neo4j AuraDB Free** cloud credentials):
```env
# LLM provider API key (auto-detects OpenAI, Gemini, Groq, HuggingFace Router, or Ollama)
LLM_API_KEY=your_api_key_here
# Optional: LLM_PROVIDER=openai | gemini | groq | huggingface | openai_compatible | ollama
# Optional: LLM_MODEL=gpt-4o-mini

# Local Docker Neo4j defaults
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=hr_attrition_dev_password
NEO4J_DATABASE=neo4j
```

Start the local Neo4j container:
```bash
docker compose up -d
```

### 3. Build Saved Artifacts & Seed Databases (Phase 1)
```bash
# Step 1 (Implemented): Train and save the Scikit-Learn classification model
# Note: artifacts/attrition_model.joblib is already included and can be regenerated with:
uv run python src/ml/train_model.py

# Step 2 (Implemented): Chunk, embed locally, and persist HR documents in ChromaDB
uv run python src/rag/ingest_chroma.py

# Step 3 (Implemented): Seed the Neo4j graph (idempotent; safe to re-run)
uv run python src/graph/seed_neo4j.py
# Or paste and run neo4j/seed.cypher inside Neo4j Browser (http://localhost:7474) / AuraDB Query console
```

### 4. Verify Tools & Agent Independently
```bash
# Run the full test suite (Phase 1 tools + Phase 2 agent loop tests)
uv run pytest

# Or run individual test suites
uv run pytest tests/test_ml_tool.py
uv run pytest tests/test_vector_tool.py
uv run pytest tests/test_graph_tool.py
uv run pytest tests/test_agent_loop.py
```

### 5. Run the LangGraph Agent
```bash
# Option A: Rich AI CLI (interactive mode with live tool traces & Markdown tables)
uv run python src/cli.py

# CLI single-query mode (with optional --trace for full tool JSON)
uv run python src/cli.py -q "What is our policy on overtime limits?" --trace

# Option B: Streamlit Web Chat GUI (opens in browser)
uv run streamlit run src/app.py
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
   *"Assess attrition risk for a Sales Executive in Sales earning $3,100/month, 2 years at company, 2 years since last promotion, OverTime=Yes, JobSatisfaction=1, WorkLifeBalance=1. Recommend eligible support programs and cite relevant HR policies."*
5. **Hypothetical "What-If" Comparison (Multiple ML Calls):**
   *"For that same Sales Executive, how much would their attrition risk change if we stopped their overtime and improved job satisfaction to 3?"*