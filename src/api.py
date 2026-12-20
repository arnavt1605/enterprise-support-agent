"""HTTP entry points for the same local LangGraph used by Streamlit."""
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.graph import agent_graph

app = FastAPI(title="Enterprise Support Agent")


class InvokeRequest(BaseModel):
    query: str
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool


def _result(thread_id: str) -> dict:
    snapshot = agent_graph.get_state({"configurable": {"thread_id": thread_id}})
    return {"thread_id": thread_id, "paused": "execute_refund_node" in (snapshot.next or ()),
            "state": dict(snapshot.values)}


@app.get("/health")
def health():
    return {"status": "ok", "model": "llama3.1:8b"}


@app.post("/invoke")
def invoke(request: InvokeRequest):
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")
    thread_id = request.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    agent_graph.invoke({"user_query": request.query.strip()}, config=config)
    return _result(thread_id)


@app.post("/approve/{thread_id}")
def approve(thread_id: str, request: ApprovalRequest):
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = agent_graph.get_state(config)
    if "execute_refund_node" not in (snapshot.next or ()):
        raise HTTPException(status_code=409, detail="thread is not awaiting refund approval")
    agent_graph.update_state(config, {"human_approved": request.approved})
    agent_graph.invoke(None, config=config)
    return _result(thread_id)
