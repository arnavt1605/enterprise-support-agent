"""Append a small, repeatable support-policy expansion without touching existing rows."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent
POLICIES = [
    ("Can I get a partial refund if only one item is damaged?", "refund", "For a multi-item order, request a refund for only the affected item. The amount depends on that item's paid price and any applicable discount allocation; support must verify the order before confirming it."),
    ("My parcel arrived damaged. When should I report it?", "wrong_item", "Report a damaged or defective delivery through Your Orders within the return window shown for that item. Share photos of the item and packaging when asked; eligibility and remedy depend on the listing."),
    ("Where will my cash-on-delivery refund go?", "refund", "For Pay on Delivery orders, choose an eligible bank transfer or Amazon Pay balance during the return flow. Check the refund status in Your Orders; the receiving time depends on the selected method and bank processing."),
    ("When does a UPI payment refund reach me?", "refund", "A prepaid UPI refund is sent to the original payment source after the return is accepted. The bank or payment provider can take additional time to post the credit; use the refund reference in Your Orders if it is delayed."),
    ("Can I claim compensation for a late parcel?", "delay", "A late delivery does not automatically qualify for compensation. Check whether the order had a guaranteed delivery promise and its eligibility terms; contact Customer Service if that promise was missed."),
    ("How do I download the tax invoice?", "policy", "For an eligible order, open Your Orders and select Invoice or Download Invoice. GST details appear only when the seller issued a tax invoice with the applicable billing information."),
    ("I want a senior support agent to review my case.", "escalation", "If the first support response does not resolve the issue, ask Customer Service to escalate the case to a senior agent. Provide the order ID, prior case reference, and a short account of the unresolved issue."),
    ("Are opened hygiene products returnable?", "policy", "Some categories, including certain hygiene and personal-care products, may be marked non-returnable on the product page. A damaged, defective, or incorrect item should still be reported to Customer Service for an eligibility review."),
    ("Will I get my coupon back after a return?", "refund", "A refund covers the amount actually paid after discounts, subject to the order's refund terms. A promotional coupon is not automatically reissued when an item is returned; check the coupon's terms."),
    ("What happens to a gift card used on a cancelled order?", "refund", "When an order paid with gift-card balance is cancelled or refunded, the eligible gift-card portion is credited back to that balance. Any amount paid by another method follows that method's refund route."),
    ("My device stopped working under warranty.", "policy", "For a product fault after the return window, check the product's warranty terms and contact the manufacturer or authorised service provider. Keep the invoice and serial number for a warranty claim."),
    ("Can I cancel a package after it ships?", "cancellation", "Once an order has been dispatched, cancellation may no longer be available in Your Orders. If eligible, request a return after delivery or contact Customer Service about delivery options."),
    ("What if only one item from a bundle is missing?", "wrong_item", "For a missing item in a multi-item delivery, verify whether it has a separate shipment in Your Orders. If not, report the missing item with the order ID and package details so support can investigate."),
    ("Can I change the refund destination?", "refund", "The available refund destination depends on the original payment method and the return flow. Do not promise a transfer to a new payment account; Customer Service can review available options."),
    ("My return pickup failed twice.", "escalation", "If a scheduled return pickup fails, use Your Orders to reschedule where offered. If repeated attempts fail, contact Customer Service with the pickup dates and order ID to arrange another resolution."),
    ("Can I return a personalised item?", "policy", "A customised or personalised item may be excluded from change-of-mind returns as stated on its listing. Report damage, defects, or a wrong item promptly for a case-specific review."),
]
TESTS = [
    ("Could you credit just the broken item in ORD10031?", "refund", 0),
    ("The box for ORD10032 was crushed and the device is faulty. What next?", "wrong_item", 1),
    ("How does money come back when I paid at the door?", "refund", 2),
    ("My UPI reversal still hasn't appeared for ORD10033.", "refund", 3),
    ("ORD10034 missed the promised arrival date. Is there a delivery-fee remedy?", "delay", 4),
    ("Where can I find a GST bill for ORD10035?", "policy", 5),
    ("Please have a supervisor review my unresolved complaint.", "escalation", 6),
    ("Can I send back an unsealed grooming product?", "policy", 7),
    ("If I return ORD10036, do I recover the promo code value?", "refund", 8),
    ("I used a voucher on ORD10037. Where does that portion return?", "refund", 9),
    ("Can I stop ORD10038 now that tracking says shipped?", "cancellation", 11),
    ("Can you give me investment advice instead?", "out_of_scope", None),
]

def expand():
    for name, entries in (("train.jsonl", POLICIES), ("test.jsonl", TESTS)):
        path = DATA / name
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        existing = {row["query"] for row in rows}
        all_ids = [json.loads(line)["id"] for split in ("train.jsonl", "validation.jsonl", "test.jsonl")
                   for line in (DATA / split).read_text(encoding="utf-8").splitlines() if line.strip()]
        next_id = max(all_ids) + 1
        added = []
        for entry in entries:
            query, intent = entry[:2]
            if query in existing:
                continue
            answer = entry[2] if name == "train.jsonl" else (f"Apply the policy for: {POLICIES[entry[2]][0]}" if entry[2] is not None else "Refer this request to a suitable specialist; it is beyond order support.")
            added.append({"id": next_id, "query": query, "intent": intent,
                          "sentiment": "neutral", "difficulty": "medium", "answer": answer})
            next_id += 1
        with path.open("a", encoding="utf-8") as output:
            for row in added:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: added {len(added)} rows")

if __name__ == "__main__":
    expand()
