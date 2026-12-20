import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.schemas import AgentResponse, HallucinationGrade, RouterDecision
from src.tools import get_order, issue_refund, search_policy

# Local Ollama model (deterministic for tool calling & JSON output)
llm = ChatOllama(model="llama3.1:8b", temperature=0)

REFUND_APPROVAL_THRESHOLD_INR = 2000.0


class AgentState(TypedDict):
    user_query: str
    intent: str
    order_id: str | None
    needs_rag: bool
    needs_order_lookup: bool
    needs_refund_action: bool

    retrieved_policies: str
    order_info: str
    tools_used: list[str]
    policy_citations: list[str]

    draft_answer: str
    is_grounded: bool
    grade_reason: str
    retry_count: int

    requires_human_approval: bool
    human_approved: bool | None
    refund_result: str

    final_response: dict[str, Any]
    error: str | None


def _extract_order_id(text: str) -> str | None:
    match = re.search(r"\bORD\d+\b", text.upper())
    return match.group(0) if match else None


def _extract_policy_ids(text: str) -> list[str]:
    return sorted(set(re.findall(r"POL-\d{3}", text)))


def _extract_amount(order_info: str) -> float:
    match = re.search(r"amount_inr=([0-9]+(?:\.[0-9]+)?)", order_info)
    return float(match.group(1)) if match else 0.0


# ---------------- Nodes ----------------

def planner_node(state: AgentState) -> dict[str, Any]:
    query = state["user_query"]
    router_llm = llm.with_structured_output(RouterDecision)

    try:
        decision = router_llm.invoke([
            SystemMessage(content=(
                "You are an enterprise customer support router. "
                "Classify the customer request, extract any order ID (like ORD10023), "
                "and decide which tools are needed:\n"
                "- Set needs_rag=True for almost all queries (to check policy).\n"
                "- Set needs_order_lookup=True if an order ID is present.\n"
                "- Set needs_refund_action=True ONLY if the user explicitly asks to issue/process a refund now."
            )),
            HumanMessage(content=query),
        ])
        order_id = decision.order_id or _extract_order_id(query)
        return {
            "intent": decision.intent,
            "order_id": order_id,
            "needs_rag": decision.needs_rag,
            "needs_order_lookup": decision.needs_order_lookup or bool(order_id),
            "needs_refund_action": decision.needs_refund_action,
            "tools_used": [],
            "retry_count": 0,
            "error": None,
        }
    except Exception as e:
        return {"error": f"Planner failed: {e}"}


def tools_and_rag_node(state: AgentState) -> dict[str, Any]:
    query = state["user_query"]
    intent = state.get("intent", "")
    tools_used = list(state.get("tools_used", []))
    retry_count = state.get("retry_count", 0)

    retrieved_policies = state.get("retrieved_policies", "")
    order_info = state.get("order_info", "")

    try:
        if state.get("needs_rag", True) or retry_count > 0:
            search_query = query if retry_count == 0 else f"{intent} policy refund return {query}"
            retrieved_policies = search_policy.invoke(search_query)
            if "search_policy" not in tools_used:
                tools_used.append("search_policy")

        order_id = state.get("order_id")
        if state.get("needs_order_lookup") and order_id:
            order_info = get_order.invoke(order_id)
            if "get_order" not in tools_used:
                tools_used.append("get_order")

        return {
            "retrieved_policies": retrieved_policies,
            "order_info": order_info,
            "tools_used": tools_used,
            "policy_citations": _extract_policy_ids(retrieved_policies),
        }
    except Exception as e:
        return {"error": f"Tool/RAG lookup failed: {e}", "tools_used": tools_used}


def draft_node(state: AgentState) -> dict[str, Any]:
    context = f"RETRIEVED POLICIES:\n{state.get('retrieved_policies', 'None')}\n\n"
    if state.get("order_info"):
        context += f"ORDER RECORD:\n{state['order_info']}\n"

    try:
        res = llm.invoke([
            SystemMessage(content=(
                "You are a helpful enterprise customer support agent. "
                "Answer the customer's request using ONLY the provided RETRIEVED POLICIES and ORDER RECORD. "
                "Do NOT invent policies, timelines, or dollar/INR amounts not present in the context. "
                "If the retrieved policies do not directly cover the question, clearly say so and suggest escalating to a human agent. "
                "Keep your response to 2-4 concise sentences."
            )),
            HumanMessage(content=f"Customer Query: {state['user_query']}\n\n{context}"),
        ])
        return {"draft_answer": res.content.strip()}
    except Exception as e:
        return {"error": f"Drafting failed: {e}"}


def hallucination_grader_node(state: AgentState) -> dict[str, Any]:
    grader_llm = llm.with_structured_output(HallucinationGrade)
    context = (
        f"POLICIES:\n{state.get('retrieved_policies', '')}\n\n"
        f"ORDER:\n{state.get('order_info', '')}"
    )

    try:
        grade = grader_llm.invoke([
            SystemMessage(content=(
                "You are a strict hallucination grader. "
                "Check if the DRAFT ANSWER is fully supported by the POLICIES and ORDER facts. "
                "If the draft invents facts, wrong numbers, or unsupported promises, return is_grounded=False."
            )),
            HumanMessage(content=f"{context}\n\nDRAFT ANSWER:\n{state.get('draft_answer', '')}"),
        ])
        retry_count = state.get("retry_count", 0)
        if not grade.is_grounded:
            retry_count += 1

        return {
            "is_grounded": grade.is_grounded,
            "grade_reason": grade.reason,
            "retry_count": retry_count,
        }
    except Exception as e:
        # Fail safe: mark ungrounded rather than crashing
        return {
            "is_grounded": False,
            "grade_reason": f"Grader error: {e}",
            "retry_count": state.get("retry_count", 0) + 1,
        }


def approval_check_node(state: AgentState) -> dict[str, Any]:
    """Flag high-stakes refund actions for Human-in-the-Loop approval."""
    needs_refund = state.get("needs_refund_action", False)
    order_info = state.get("order_info", "")
    amount = _extract_amount(order_info)
    order_exists = bool(state.get("order_id")) and "ORDER_NOT_FOUND" not in order_info

    requires_approval = needs_refund and order_exists and (
        amount >= REFUND_APPROVAL_THRESHOLD_INR or "return_window_open=False" in order_info
    )
    # Require HITL approval for any refund request over threshold or outside return window
    return {"requires_human_approval": requires_approval}


def execute_refund_node(state: AgentState) -> dict[str, Any]:
    """Runs ONLY after human approval interrupt resumes (or auto-approved path)."""
    order_id = state.get("order_id")
    amount = _extract_amount(state.get("order_info", ""))
    approved = state.get("human_approved")
    tools_used = list(state.get("tools_used", []))

    if approved is False:
        return {
            "refund_result": "HUMAN_REJECTED",
            "final_response": AgentResponse(
                decision="denied_outside_policy",
                summary=f"A human reviewer declined the refund request for order {order_id}. {state.get('draft_answer', '')}",
                order_id=order_id,
                refund_amount_inr=0.0,
                policy_citations=state.get("policy_citations", []),
                confidence_score=0.9 if state.get("is_grounded") else 0.5,
            ).model_dump(),
        }

    try:
        res = issue_refund.invoke({"order_id": order_id, "amount_inr": amount})
        if "issue_refund" not in tools_used:
            tools_used.append("issue_refund")

        decision = "refund_approved" if "REFUND_SUCCESS" in res else "escalated_to_support"
        return {
            "refund_result": res,
            "tools_used": tools_used,
            "final_response": AgentResponse(
                decision=decision,
                summary=f"{res} {state.get('draft_answer', '')}",
                order_id=order_id,
                refund_amount_inr=amount if "REFUND_SUCCESS" in res else 0.0,
                policy_citations=state.get("policy_citations", []),
                confidence_score=0.92 if state.get("is_grounded") else 0.55,
            ).model_dump(),
        }
    except Exception as e:
        return {"error": f"Refund execution failed: {e}", "tools_used": tools_used}


def format_node(state: AgentState) -> dict[str, Any]:
    order_id = state.get("order_id")
    is_grounded = state.get("is_grounded", False)

    decision = "info_provided" if is_grounded else "escalated_to_support"
    summary = state.get("draft_answer", "")
    if not is_grounded:
        summary = f"[Flagged for review] {summary}"

    response = AgentResponse(
        decision=decision,
        summary=summary,
        order_id=order_id,
        refund_amount_inr=0.0,
        policy_citations=state.get("policy_citations", []),
        confidence_score=0.88 if is_grounded else 0.45,
    )
    return {"final_response": response.model_dump()}


def fallback_node(state: AgentState) -> dict[str, Any]:
    response = AgentResponse(
        decision="escalated_to_support",
        summary=(
            f"We encountered an internal issue while processing your request "
            f"({state.get('error', 'unknown error')}). Your case has been escalated to a human support agent."
        ),
        order_id=state.get("order_id"),
        refund_amount_inr=0.0,
        policy_citations=state.get("policy_citations", []),
        confidence_score=0.2,
    )
    return {"final_response": response.model_dump()}


# ---------------- Routing Functions ----------------

def route_after_planner(state: AgentState) -> str:
    return "fallback_node" if state.get("error") else "tools_and_rag_node"


def route_after_tools(state: AgentState) -> str:
    return "fallback_node" if state.get("error") else "draft_node"


def route_after_draft(state: AgentState) -> str:
    return "fallback_node" if state.get("error") else "hallucination_grader_node"


def route_after_grader(state: AgentState) -> str:
    if state.get("error"):
        return "fallback_node"
    if not state.get("is_grounded") and state.get("retry_count", 0) <= 1:
        return "tools_and_rag_node"
    return "approval_check_node"


def route_after_approval_check(state: AgentState) -> str:
    if not state.get("is_grounded", False):
        return "format_node"
    if state.get("requires_human_approval"):
        return "execute_refund_node"
    if state.get("needs_refund_action") and state.get("order_id") and "ORDER_NOT_FOUND" not in state.get("order_info", ""):
        return "auto_refund_node"
    return "format_node"


# ---------------- Build Graph ----------------

def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("planner_node", planner_node)
    builder.add_node("tools_and_rag_node", tools_and_rag_node)
    builder.add_node("draft_node", draft_node)
    builder.add_node("hallucination_grader_node", hallucination_grader_node)
    builder.add_node("approval_check_node", approval_check_node)
    builder.add_node("execute_refund_node", execute_refund_node)
    builder.add_node("auto_refund_node", execute_refund_node)
    builder.add_node("format_node", format_node)
    builder.add_node("fallback_node", fallback_node)

    builder.add_edge(START, "planner_node")
    builder.add_conditional_edges("planner_node", route_after_planner)
    builder.add_conditional_edges("tools_and_rag_node", route_after_tools)
    builder.add_conditional_edges("draft_node", route_after_draft)
    builder.add_conditional_edges("hallucination_grader_node", route_after_grader)
    builder.add_conditional_edges("approval_check_node", route_after_approval_check)

    builder.add_edge("execute_refund_node", END)
    builder.add_edge("auto_refund_node", END)
    builder.add_edge("format_node", END)
    builder.add_edge("fallback_node", END)

    memory = MemorySaver()
    return builder.compile(
        checkpointer=memory,
        interrupt_before=["execute_refund_node"],
    )


agent_graph = build_graph()
