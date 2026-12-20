import argparse
import json
import os
import re
import time

from src.graph import agent_graph

TEST_PATH = os.path.join("data", "test.jsonl")
OUT_PATH = os.path.join("evals", "results.json")


def has_order_id(text: str) -> bool:
    return bool(re.search(r"\bORD\d+\b", text.upper()))


def run_evaluation(limit: int | None = None):
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    if limit is not None:
        samples = samples[:limit]

    rows = []
    tool_hits = 0
    grounded_hits = 0
    schema_hits = 0
    total_latency = 0.0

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
        tool_ok = ("search_policy" in tools_used) and (
            (not expect_order_tool) or ("get_order" in tools_used)
        )
        grounded_ok = bool(state.get("is_grounded", False))
        schema_ok = bool(state.get("final_response")) or paused_for_hitl

        tool_hits += int(tool_ok)
        grounded_hits += int(grounded_ok)
        schema_hits += int(schema_ok)

        rows.append({
            "id": sample.get("id", idx),
            "intent": sample.get("intent", ""),
            "tools_used": ", ".join(tools_used),
            "tool_ok": tool_ok,
            "grounded": grounded_ok,
            "schema_ok": schema_ok,
            "hitl_paused": paused_for_hitl,
            "retries": state.get("retry_count", 0),
            "latency_s": latency,
        })

    n = len(rows) or 1
    results = {
        "summary": {
            "num_samples": len(rows),
            "tool_accuracy_pct": round(100 * tool_hits / n, 1),
            "groundedness_rate_pct": round(100 * grounded_hits / n, 1),
            "schema_compliance_pct": round(100 * schema_hits / n, 1),
            "avg_latency_s": round(total_latency / n, 2),
        },
        "rows": rows,
    }

    os.makedirs("evals", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(results["summary"], indent=2))
    print(f"Saved detailed report to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Run only first N test rows")
    args = parser.parse_args()
    run_evaluation(limit=args.limit)
