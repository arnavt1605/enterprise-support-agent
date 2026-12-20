import os
import sqlite3
from langchain_core.tools import tool
from tenacity import retry, stop_after_attempt, wait_exponential

from src.rag import get_retriever

DB_PATH = os.path.join("data", "orders.db")
_retriever = None


def _get_cached_retriever():
    global _retriever
    if _retriever is None:
        _retriever = get_retriever(k=3)
    return _retriever


@tool
@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=2), reraise=True)
def search_policy(query: str) -> str:
    """Retrieve the top 3 relevant enterprise support policy chunks from ChromaDB."""
    retriever = _get_cached_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "NO_POLICIES_FOUND"

    formatted = []
    for doc in docs:
        pid = doc.metadata.get("policy_id", "POL-UNK")
        intent = doc.metadata.get("intent", "general")
        formatted.append(f"[{pid} | intent={intent}] {doc.page_content}")
    return "\n\n".join(formatted)


@tool
@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=2), reraise=True)
def get_order(order_id: str) -> str:
    """Fetch order details from the SQLite orders database using an order ID (e.g., ORD10023)."""
    clean_id = order_id.strip().upper()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM orders WHERE order_id = ?", (clean_id,))
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return f"ORDER_NOT_FOUND: No record exists for {clean_id}."

    return (
        f"order_id={row['order_id']}, item={row['item_name']}, "
        f"amount_inr={row['amount_inr']}, status={row['status']}, "
        f"payment_method={row['payment_method']}, order_date={row['order_date']}, "
        f"return_window_open={bool(row['return_window_open'])}, "
        f"refund_issued={bool(row['refund_issued'])}"
    )


@tool
@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=2), reraise=True)
def issue_refund(order_id: str, amount_inr: float) -> str:
    """Mark a refund as issued in the SQLite orders database for a verified order."""
    clean_id = order_id.strip().upper()
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        cur.execute("SELECT refund_issued FROM orders WHERE order_id = ?", (clean_id,))
        row = cur.fetchone()
        if not row:
            return f"REFUND_FAILED: Order {clean_id} not found."
        if row[0] == 1:
            return f"REFUND_ALREADY_ISSUED: Order {clean_id} has already been refunded."

        cur.execute("UPDATE orders SET refund_issued = 1 WHERE order_id = ?", (clean_id,))
        conn.commit()
    finally:
        conn.close()

    return f"REFUND_SUCCESS: Refund of INR {amount_inr:.2f} issued for order {clean_id}."
