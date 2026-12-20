import json
import os
import sqlite3
import time
import uuid

import streamlit as st

from src.graph import agent_graph
from src.graph import REFUND_APPROVAL_THRESHOLD_INR

EVAL_RESULTS_PATH = os.path.join("evals", "results.json")

NODE_LABELS = {
    "planner_node": "Planning intent & deciding tools...",
    "tools_and_rag_node": "Retrieving enterprise policies (ChromaDB) & order record (SQLite)...",
    "draft_node": "Drafting policy-grounded response...",
    "hallucination_grader_node": "Running hallucination / groundedness check...",
    "approval_check_node": "Checking human-in-the-loop approval policy...",
    "execute_refund_node": "Executing refund action...",
    "auto_refund_node": "Executing eligible refund action...",
    "format_node": "Formatting structured JSON response...",
    "fallback_node": "Handling error & escalating to support...",
}

st.set_page_config(page_title="Customer Support", page_icon="C", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.2rem; max-width: 1120px; }
    h1, h2, h3 { color: #f2f5f9; letter-spacing: -.025em; }
    [data-testid="stAppViewContainer"] { background: #111923; color: #f2f5f9; }
    [data-testid="stSidebar"] { background: #192432; color: #f2f5f9; }
    [data-testid="stMetric"] { background: #202e40; border: 1px solid #34465a; border-radius: 12px; padding: 14px; }
    [data-testid="stMetric"] label, [data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f2f5f9 !important; }
    [data-testid="stMetric"] [data-testid="stMetricDelta"] { color: #a9bacd !important; }
    [data-testid="stAlert"] { border-radius: 12px; }
    div.stButton > button[kind="primary"] { background: #1458a5; border-color: #1458a5; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Customer Support")
st.caption("Get help with orders, deliveries, returns, refunds, and account questions.")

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


def reset_session():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.query_input = ""
    st.session_state.last_state = None
    st.session_state.last_latency = 0.0
    st.session_state.node_trace = []
    st.session_state.awaiting_approval = False


with st.sidebar:
    st.subheader("Support desk")
    st.caption("Ask a question about an order or our support policies. Include an order ID when you have one.")
    st.divider()
    st.markdown("**Service status**")
    try:
        import chromadb
        policies_count = chromadb.PersistentClient(path=os.path.join("data", "chroma_db")).get_collection("enterprise_policies").count()
    except Exception:
        policies_count = 0
    try:
        with sqlite3.connect(os.path.join("data", "orders.db")) as connection:
            orders_count = connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    except (sqlite3.Error, OSError):
        orders_count = 0
    st.write(f"Policy articles: **{policies_count}**")
    st.write(f"Orders available: **{orders_count}**")
    st.caption(f"Refunds of ₹{REFUND_APPROVAL_THRESHOLD_INR:,.0f} or more need review.")
    st.divider()
    st.button("Start new conversation", width="stretch", on_click=reset_session)


tab_demo, tab_evals = st.tabs(["Support", "Evaluation"])

with tab_demo:
    st.subheader("How can we help?")
    st.write("Describe the issue in your own words. We will check relevant policies and your order details before responding.")
    help_a, help_b, help_c = st.columns(3)
    with help_a.container(border=True):
        st.markdown("**Orders and delivery**")
        st.caption("Check an order or ask about a delayed shipment.")
    with help_b.container(border=True):
        st.markdown("**Returns and refunds**")
        st.caption("Get help with a damaged item, return, or refund.")
    with help_c.container(border=True):
        st.markdown("**Policies and account**")
        st.caption("Ask about invoices, eligibility, or further support.")
    st.write("")
    st.text_area(
        "Your message",
        key="query_input",
        placeholder="For example: I received the wrong item for order ORD10029. What can I do?",
        height=130,
    )
    st.caption("Include an order ID such as ORD10029 if your question is about a purchase.")
    run_clicked = st.button("Send message", type="primary", width="stretch")

    if run_clicked:
        cleaned_query = st.session_state.query_input.strip()
        if not cleaned_query:
            st.warning("Please enter a message before sending.")
        else:
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.node_trace = []
            st.session_state.last_state = None
            st.session_state.awaiting_approval = False

            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            t0 = time.time()

            with st.status("Reviewing your request...", expanded=True) as status:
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
        st.warning("Awaiting support review")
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
        st.subheader("Support response")
        if final.get("decision") == "escalated_to_support":
            st.warning("This request needs a support specialist.")
        st.markdown(final.get("summary", ""))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", final.get("decision", "—").replace("_", " ").title())
        m2.metric("Order ID", final.get("order_id") or "None")
        m3.metric("Refund (INR)", f"₹{final.get('refund_amount_inr', 0.0):.2f}")
        m4.metric("Confidence", f"{final.get('confidence_score', 0.0):.2f}")

        with st.expander("Response details"):
            st.json(final)

    # ---- Per-Request Trace & Reliability Panel ----
    if state:
        with st.expander("How this response was prepared", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            grounded = state.get("is_grounded")
            if st.session_state.awaiting_approval:
                st.warning("Paused for support review")
            elif grounded and state.get("final_response", {}).get("decision") != "escalated_to_support":
                st.success("Grounding check passed")
            else:
                st.error("Grounding check needs review")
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
            with st.expander("Retrieved Policies & Order Record"):
                st.markdown("**Retrieved Policies**")
                st.code(state.get("retrieved_policies") or "None", language="text")
                st.markdown("**Order Record**")
                st.code(state.get("order_info") or "None", language="text")

with tab_evals:
    st.subheader("Quality checks")
    st.write("Offline test results from customer support requests. These checks help review routing and response structure; they do not replace human review of answer accuracy.")
    if os.path.exists(EVAL_RESULTS_PATH):
        with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        summary = data.get("summary", {})
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Tool selection", f"{summary.get('tool_accuracy_pct', 0):.1f}%")
        e2.metric("Intent routing", f"{summary.get('intent_accuracy_pct', 0):.1f}%")
        e3.metric("Model grounding check", f"{summary.get('groundedness_rate_pct', 0):.1f}%")
        e4.metric("Schema compliance", f"{summary.get('schema_compliance_pct', 0):.1f}%")

        st.caption(f"{summary.get('num_samples', 0)} of {summary.get('total_test_rows', 0)} test requests evaluated. The evaluator checks all three splits for exact overlap and near-duplicate questions before running. Average response time: {summary.get('avg_latency_s', 0):.1f} seconds. Tool selection measures required tool use, and grounding is the model grader's judgment; neither is an independent answer-accuracy score.")
        st.dataframe(data.get("rows", []), width="stretch")
    else:
        st.info("No evaluation results yet. Run `python -m evals.run_eval` to generate `evals/results.json`.")
