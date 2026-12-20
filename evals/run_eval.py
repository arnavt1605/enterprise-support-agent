import argparse
from difflib import SequenceMatcher
import json
import os
import re
import shutil
import tempfile
import time

from src.graph import agent_graph
from src.schemas import AgentResponse
import src.tools as support_tools

TEST_PATH = os.path.join("data", "test.jsonl")
OUT_PATH = os.path.join("evals", "results.json")


def has_order_id(text: str) -> bool:
    return bool(re.search(r"\bORD\d+\b", text.upper()))


def run_evaluation(limit: int | None = None):
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join("data", "train.jsonl"), "r", encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join("data", "validation.jsonl"), "r", encoding="utf-8") as f:
        validation_rows = [json.loads(line) for line in f if line.strip()]
    def values(rows, field):
        return {row[field].strip().casefold() for row in rows}
    for left, right in ((train_rows, validation_rows), (train_rows, samples), (validation_rows, samples)):
        for field in ("query", "answer"):
            if values(left, field) & values(right, field):
                raise ValueError(f"Exact {field} overlap between dataset splits; clean data before evaluation")
        for a in left:
            for b in right:
                if SequenceMatcher(None, a["query"].casefold(), b["query"].casefold()).ratio() >= 0.85:
                    raise ValueError(f"Near-duplicate questions across splits: {a['id']} and {b['id']}")
    total_test_rows = len(samples)
    excluded_overlap = 0

    if limit is not None:
        samples = samples[:limit]

    rows = []
    tool_hits = 0
    intent_hits = 0
    grounded_hits = 0
    schema_hits = 0
    total_latency = 0.0

    original_db_path = support_tools.DB_PATH
    temporary_directory = tempfile.TemporaryDirectory()
    support_tools.DB_PATH = os.path.join(temporary_directory.name, "orders.db")
    shutil.copy2(original_db_path, support_tools.DB_PATH)

    for idx, sample in enumerate(samples, start=1):
        query = sample["query"]
        expect_order_tool = has_order_id(query)
        config = {"configurable": {"thread_id": f"eval-{idx}"}}

        print(f"[{idx}/{len(samples)}] Running: {query[:65]}...")
        t0 = time.time()
        state = agent_graph.invoke({"user_query": query}, config=config)
        latency = round(time.time() - t0, 2)
        total_latency += latency

        snapshot = agent_graph.get_state(config)
        paused_for_hitl = "execute_refund_node" in (snapshot.next or ())

        tools_used = state.get("tools_used", [])
        tool_ok = ("search_policy" in tools_used) and (("get_order" in tools_used) == expect_order_tool)
        grounded_ok = bool(state.get("is_grounded", False))
        try:
            AgentResponse.model_validate(state["final_response"])
            schema_ok = True
        except (KeyError, ValueError):
            schema_ok = paused_for_hitl
        expected_intent = sample.get("intent", "")
        if expected_intent in ("general", "escalation", "out_of_scope"):
            expected_intent = "other"
        intent_ok = state.get("intent") == expected_intent

        tool_hits += int(tool_ok)
        intent_hits += int(intent_ok)
        grounded_hits += int(grounded_ok)
        schema_hits += int(schema_ok)

        rows.append({
            "id": sample.get("id", idx),
            "query": query,
            "intent": sample.get("intent", ""),
            "tools_used": ", ".join(tools_used),
            "tool_ok": tool_ok,
            "routed_intent": state.get("intent", ""),
            "intent_ok": intent_ok,
            "grounded": grounded_ok,
            "schema_ok": schema_ok,
            "hitl_paused": paused_for_hitl,
            "retries": state.get("retry_count", 0),
            "latency_s": latency,
            "reference_answer": sample.get("answer", ""),
            "agent_answer": state.get("final_response", {}).get("summary", state.get("draft_answer", "")),
            "grader_reason": state.get("grade_reason", ""),
        })

    n = len(rows) or 1
    results = {
        "summary": {
            "num_samples": len(rows),
            "excluded_exact_overlap": excluded_overlap,
            "total_test_rows": total_test_rows,
            "tool_accuracy_pct": round(100 * tool_hits / n, 1),
            "intent_accuracy_pct": round(100 * intent_hits / n, 1),
            "groundedness_rate_pct": round(100 * grounded_hits / n, 1),
            "schema_compliance_pct": round(100 * schema_hits / n, 1),
            "avg_latency_s": round(total_latency / n, 2),
        },
        "rows": rows,
    }

    os.makedirs("evals", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    support_tools.DB_PATH = original_db_path
    temporary_directory.cleanup()

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(results["summary"], indent=2))
    print(f"Saved detailed report to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Run only first N test rows")
    args = parser.parse_args()
    run_evaluation(limit=args.limit)
