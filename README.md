# Enterprise Support Agent

A local support demo using Ollama, LangGraph, ChromaDB, and SQLite. It routes customer requests, retrieves policy passages and order records, checks drafted answers for grounding, and pauses high-value refunds for human review.

```mermaid
flowchart LR
    UI[Streamlit or FastAPI] --> G[LangGraph planner]
    G --> R[ChromaDB policy retrieval]
    G --> O[SQLite order lookup]
    R --> D[Ollama draft and grounding check]
    O --> D
    D --> H{Refund approval needed?}
    H -->|Yes| A[Human approve or reject]
    H -->|No| F[Structured response]
    A --> F
```

## Local run

Start Ollama with the `llama3.1:8b` model available. From the repository root, install dependencies and build the local database and policy index once:

```powershell
python -m pip install -r requirements.txt
python src/seed_db.py
python src/rag.py
```

Then run these in separate terminals:

```powershell
python -m streamlit run app.py
python -m uvicorn src.api:app --reload
```

To rebuild local data after changing the dataset, run `python data/expand_dataset.py`, `python src/seed_db.py`, and `python src/rag.py`. The expansion script is safe to rerun. The API exposes `GET /health`, `POST /invoke` with `{"query":"..."}`, and `POST /approve/{thread_id}` with `{"approved":true}` or `false` after a pause. The Streamlit UI has the same approval flow.

## Offline evaluation

Run `python -m evals.run_eval` to recheck all 35 test rows. The evaluator stops if any pair of splits has exact query or answer overlap, or if a cross-split query pair reaches 0.85 character similarity. It uses a temporary orders database so refund tests do not change demo orders. Metrics and row-level answers are saved in `evals/results.json`.

| Metric | Full 35-row result |
| --- | ---: |
| Tool selection accuracy | 100.0% (35/35) |
| Intent routing accuracy | 60.0% (21/35) |
| Model grounding pass rate | 97.1% (34/35) |
| Schema compliance | 100.0% (35/35) |
| Average latency | 45.79 s |

The splits have been cleaned without dropping rows. The 100% tool score checks only whether policy retrieval ran and whether an order lookup matched the presence of an order ID; it does not score retrieval relevance. Grounding is the model grader's own judgment, not an independent fact check or answer-correctness score. Intent routing is currently the clearest measured weakness, especially for escalation and out-of-scope requests.

## Production Trade-offs

- Local CPU `llama3.1:8b` keeps data on the machine but has higher latency than a hosted LLM; this demo is suited to review rather than high-volume serving.
- LangGraph `MemorySaver` holds checkpoints in process memory. Production deployments need a persistent checkpointer so approval threads survive restarts and multiple workers.
- Embedded ChromaDB is simple for a single instance. A managed vector database would help with shared storage, scaling, and operations across replicas.

The Dockerfile runs the API; it also needs access to an Ollama service and locally indexed data. Run the build and seed steps before serving real queries.
