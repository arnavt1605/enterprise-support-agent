import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
import random

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "orders.db")
SPLITS = ["train.jsonl", "validation.jsonl", "test.jsonl"]

STATUSES = ["delivered", "shipped", "processing", "out_for_delivery"]
PAYMENT_METHODS = ["UPI", "Credit Card", "Cash on Delivery", "Amazon Pay"]
ITEMS = [
    "Wireless Bluetooth Earbuds",
    "Mechanical Keyboard",
    "Stainless Steel Water Bottle",
    "USB-C Hub Adapter",
    "Running Shoes (Size 9)",
    "Smartwatch Fitness Band",
    "Laptop Backpack 30L",
    "Ceramic Coffee Mug Set",
]

def extract_order_ids() -> dict[str, str]:
    """Scan all splits and map ORD ID -> intent (used for realistic order state)."""
    order_map: dict[str, str] = {}
    for split in SPLITS:
        path = os.path.join(DATA_DIR, split)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids = re.findall(r"\bORD\d+\b", row.get("query", ""))
                for oid in ids:
                    if oid not in order_map:
                        order_map[oid] = row.get("intent", "general")
    return order_map

def seed_database():
    os.makedirs(DATA_DIR, exist_ok=True)
    order_map = extract_order_ids()
    rng = random.Random(42)  

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS orders")
    cur.execute("""
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            item_name TEXT NOT NULL,
            amount_inr REAL NOT NULL,
            status TEXT NOT NULL,
            payment_method TEXT NOT NULL,
            order_date TEXT NOT NULL,
            return_window_open INTEGER NOT NULL,
            refund_issued INTEGER NOT NULL DEFAULT 0,
            issue_context TEXT
        )
    """)

    today = datetime.now()
    for oid, intent in sorted(order_map.items()):
        # Make order state realistic based on the query intent
        if intent in ("cancellation", "delay"):
            status = rng.choice(["processing", "shipped", "out_for_delivery"])
            days_ago = rng.randint(1, 5)
            return_open = 1
        elif intent in ("refund", "wrong_item"):
            status = "delivered"
            days_ago = rng.randint(3, 18)
            return_open = 1 if days_ago <= 15 else 0
        else:
            status = rng.choice(STATUSES)
            days_ago = rng.randint(2, 12)
            return_open = 1

        amount = rng.choice([499, 899, 1499, 1850, 2499, 3299, 4999, 7499])
        order_date = (today - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        cur.execute(
            """
            INSERT INTO orders (
                order_id, item_name, amount_inr, status,
                payment_method, order_date, return_window_open,
                refund_issued, issue_context
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                oid,
                rng.choice(ITEMS),
                float(amount),
                status,
                rng.choice(PAYMENT_METHODS),
                order_date,
                return_open,
                intent,
            ),
        )

    conn.commit()
    conn.close()
    print(f"Seeded {len(order_map)} orders into {DB_PATH}")

if __name__ == "__main__":
    seed_database()
