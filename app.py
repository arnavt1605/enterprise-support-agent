import json
import os
import time
import uuid

import streamlit as st

from src.graph import agent_graph

EVAL_RESULTS_PATH = os.path.join("evals", "results.json")

NODE_LABELS = {
    "planner_node": "Planning intent & deciding tools...",
    "tools_and_rag_node": "Retrieving enterprise policies (ChromaDB) & order record (SQLite)...",
    "draft_node": "Drafting policy-grounded response...",
    "hallucination_grader_node": "Running hallucination / groundedness check...",
    "approval_check_node": "Checking human-in-the-loop approval policy...",
    "execute_refund_node": "Executing refund action...",
    "format_node": "Formatting structured JSON response...",
    "fallback_node": "Handling error & escalating to support...",
}

st.set_page_config(page_title="Enterprise Support Agent", page_icon="🤖", layout="wide")

# Subtle clean spacing and card feel
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    .stAlert { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Agentic Enterprise Customer Support")
st.caption("Local Ollama (`llama3.1:8b`) · LangGraph · ChromaDB RAG · SQLite Orders · HITL Approval")

# Session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "last_state" not in st.session_state:
    st.session_state.last_state = None
if "last_latency" not in st.session_state:
    st.session_state.last_latency = 0.0
if "node_trace" not in st.session_state:
    st.session_state.node_trace = []
if "awaiting_approval" not in st.session_state:
    st.session_state.awaiting_approval = False


def set_preset(text: str):
    st.session_state.query_input = text


tab_demo, tab_evals = st.tabs(["Agent Demo", "Evaluation Metrics"])

with tab_demo:
    st.markdown("**Quick Presets**")
    p1, p2, p3 = st.columns(3)
    p1.button(
        "Shipping fee refund (ORD10023)",
        width="stretch",
        on_click=set_preset,
        args=("Do I get the shipping fee refunded too for order ORD10023?",),
    )
    p2.button(
        "Trigger HITL refund approval",
        width="stretch",
        on_click=set_preset,
        args=("Please issue a refund right now for order ORD10023.",),
    )
    p3.button(
        "General policy question",
        width="stretch",
        on_click=set_preset,
        args=("How do I exchange a gift item if I have a gift receipt?",),
    )

    st.text_area(
        "Customer Request",
        key="query_input",
        placeholder="e.g., I received the wrong item for order ORD10029. Please issue a refund.",
        height=95,
    )

    run_clicked = st.button("Run Agent", type="primary")

    if run_clicked:
        cleaned_query = st.session_state.query_input.strip()
        if not cleaned_query:
            st.warning("Please enter a customer request or click one of the presets above.")
        else:
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.node_trace = []
            st.session_state.last_state = None
            st.session_state.awaiting_approval = False

            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            t0 = time.time()

            with st.status("Running agent workflow...", expanded=True) as status:
                merged_state = {"user_query": cleaned_query}
                try:
                    for event in agent_graph.stream({"user_query": cleaned_query}, config=config):
                        for node_name, node_output in event.items():
                            elapsed = round(time.time() - t0, 1)
                            label = NODE_LABELS.get(node_name, node_name)
                            st.write(f"`{elapsed:>4.1f}s` · **{node_name}** — {label}")
                            st.session_state.node_trace.append(f"{elapsed}s · {node_name}")
                            if isinstance(node_output, dict):
                                merged_state.update(node_output)

                    snapshot = agent_graph.get_state(config)
                    paused = "execute_refund_node" in (snapshot.next or ())
                    st.session_state.last_state = dict(snapshot.values) if snapshot.values else merged_state
                    st.session_state.awaiting_approval = paused
                    st.session_state.last_latency = round(time.time() - t0, 2)

                    if paused:
                        status.update(
                            label=f"Paused for human approval ({st.session_state.last_latency}s)",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        status.update(
                            label=f"Completed in {st.session_state.last_latency}s",
                            state="complete",
                            expanded=False,
                        )
                except Exception as e:
                    st.session_state.last_latency = round(time.time() - t0, 2)
                    status.update(label="Agent execution failed", state="error", expanded=True)
                    st.error(f"Error while running graph: {e}")

    state = st.session_state.last_state

    # ---- Human-in-the-Loop Interrupt Banner ----
    if state and st.session_state.awaiting_approval:
        st.divider()
        st.warning(
            f"**Human-in-the-Loop Approval Required** — Agent paused before executing refund for "
            f"`{state.get('order_id')}`."
        )
        st.markdown(f"**Proposed Summary:** {state.get('draft_answer', '')}")
        if state.get("order_info"):
            st.code(state["order_info"], language="text")

        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        btn_a, btn_b, _ = st.columns([1, 1, 4])

        if btn_a.button("Approve Refund", type="primary", width="stretch"):
            with st.status("Resuming graph & executing refund...", expanded=True) as status:
                agent_graph.update_state(config, {"human_approved": True})
                t0 = time.time()
                resumed = agent_graph.invoke(None, config=config)
                st.session_state.last_latency = round(st.session_state.last_latency + (time.time() - t0), 2)
                st.session_state.last_state = resumed
                st.session_state.awaiting_approval = False
                status.update(label="Refund approved and executed", state="complete", expanded=False)
            st.rerun()

        if btn_b.button("Reject Refund", width="stretch"):
            with st.status("Recording rejection...", expanded=True) as status:
                agent_graph.update_state(config, {"human_approved": False})
                t0 = time.time()
                resumed = agent_graph.invoke(None, config=config)
                st.session_state.last_latency = round(st.session_state.last_latency + (time.time() - t0), 2)
                st.session_state.last_state = resumed
                st.session_state.awaiting_approval = False
                status.update(label="Refund rejected", state="complete", expanded=False)
            st.rerun()

    # ---- Final Structured Response ----
    elif state and state.get("final_response"):
        st.divider()
        final = state["final_response"]
        st.subheader("Structured Response")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Decision", final.get("decision", "—"))
        m2.metric("Order ID", final.get("order_id") or "None")
        m3.metric("Refund (INR)", f"₹{final.get('refund_amount_inr', 0.0):.2f}")
        m4.metric("Confidence", f"{final.get('confidence_score', 0.0):.2f}")

        st.info(final.get("summary", ""))

        with st.expander("Raw Structured JSON (`AgentResponse`)"):
            st.json(final)

    # ---- Per-Request Trace & Reliability Panel ----
    if state:
        with st.expander("Trace & Reliability (This Request)", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            grounded = state.get("is_grounded")
            c1.metric("Hallucination Check", "PASS" if grounded else "FAIL")
            c2.metric("Retries", str(state.get("retry_count", 0)))
            c3.metric("Latency", f"{st.session_state.last_latency} s")
            c4.metric(
                "Schema Valid",
                "YES" if state.get("final_response") else ("PAUSED" if st.session_state.awaiting_approval else "NO"),
            )
            st.write("**Tools Invoked:**", state.get("tools_used", []) or "None")
            st.write("**Policy Citations:**", state.get("policy_citations", []) or "None")
            if state.get("grade_reason"):
                st.write("**Grader Reason:**", state["grade_reason"])
            if st.session_state.node_trace:
                st.write("**Execution Trace:**", " → ".join(st.session_state.node_trace))
            if state.get("error"):
                st.error(f"Handled Error: {state['error']}")

with tab_evals:
    st.subheader("Offline Evaluation Metrics (`test.jsonl`)")
    if os.path.exists(EVAL_RESULTS_PATH):
        with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        summary = data.get("summary", {})
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Tool Selection Accuracy", f"{summary.get('tool_accuracy_pct', 0):.1f}%")
        e2.metric("Groundedness Pass Rate", f"{summary.get('groundedness_rate_pct', 0):.1f}%")
        e3.metric("Schema Compliance", f"{summary.get('schema_compliance_pct', 0):.1f}%")
        e4.metric("Avg Latency", f"{summary.get('avg_latency_s', 0):.1f} s")

        st.caption(f"Evaluated on {summary.get('num_samples', 0)} untouched test rows from `data/test.jsonl`.")
        st.dataframe(data.get("rows", []), width="stretch")
    else:
        st.info("No evaluation results yet. Run `python -m evals.run_eval` to generate `evals/results.json`.")
