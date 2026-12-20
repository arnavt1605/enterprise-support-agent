"""Repair held-out examples while retaining every row ID and the JSONL schema."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent

# Distinct, natural questions for rows that repeated another split or test row.
QUERY_FIXES = {
    106: "Hi, is this the right place to ask for help?",
    108: "My package did not include one of the products. What should I report?",
    110: "Does a membership change how long I have to return an item?",
    137: "The clothing size I received is incorrect. What are my options?",
    143: "Can someone help me with a purchase question?",
    144: "Is there a limit on paying for an order at delivery?",
    145: "I am frustrated and need help finding the right support team.",
    150: "Can I remove one product from ORD10025 without cancelling everything?",
    136: "My complaint is still unresolved. How can I request a supervisor?",
    109: "Tracking says ORD10008 is on its way. Is stopping a seller shipment still possible?",
    111: "I noticed ORD10002 disappeared from my active purchases. Can support explain the cancellation?",
    116: "Could the money for ORD10007 be returned as account balance rather than to my card?",
    118: "Please remove one product from ORD10009 and leave the remaining products active.",
    120: "The product delivered under ORD10022 differs from my selection. Could it be replaced?",
    121: "These shoes do not fit. Is a same-product replacement available?",
    122: "There has been no tracking movement for ORD10017 since the expected arrival date.",
    124: "Where should I look for the credit progress on ORD10022?",
    125: "For ORD10012, what happens to the payment if I remove one line item?",
    126: "Can a single product be taken off a multi-product purchase, and when is its money returned?",
    129: "My earlier support conversation did not solve anything. Who can review it at a higher level?",
    130: "I placed a purchase by mistake and the parcel has not left yet. What can I do?",
    133: "The parcel for ORD10013 has fewer products than the packing list. How is this resolved?",
    134: "Only part of the purchase under ORD10001 was in the box. Where do I report the shortage?",
    135: "Where can I see the progress of a pending return credit?",
    138: "The payment for ORD10011 has not come back after my return. Where should I check?",
    140: "Can I speak to customer care in a regional Indian language?",
    141: "ORD10004 is still being prepared. How can I stop it going out?",
    142: "My bank cannot find the return credit for ORD10024. Is there a reference I can share?",
    146: "The contents of ORD10011 do not match my purchase confirmation. How do I report that?",
}

# Each answer is a concise reference for the question, not a copy of indexed policy text.
# Validation and test use independently worded versions of the same policy facts.
REFERENCES = {
    "greeting": ("A support representative can help with an order or policy question once the customer describes the issue.", "Ask the customer what order or support issue they need help with."),
    "cancel_before": ("An eligible order can be cancelled in Your Orders before dispatch; after shipping, a return may be needed.", "Use the cancellation option before the parcel ships. After dispatch, check return eligibility instead."),
    "cancel_seller": ("A seller-shipped order has a short direct-cancellation period; later requests before dispatch go to the seller.", "For a third-party shipment, request cancellation from the seller if the immediate cancellation window has passed."),
    "cancel_partial": ("A cancelled item in a multi-item order can have its refund deferred until the other items are fulfilled.", "When only one item is removed, its refund may wait for fulfilment of the remaining items."),
    "cancel_auto": ("The indexed policy does not establish why this particular order was cancelled; check the order record and contact support.", "A specific automatic-cancellation reason cannot be confirmed from policy alone; ask support to review the order."),
    "wrong_item": ("Report an incorrect or missing product within its return window with the order details so a remedy can be reviewed.", "Use the order's return or issue flow for a wrong or absent item and include a description of the discrepancy."),
    "replacement": ("A replacement depends on the item still being return-eligible and the same product being in stock with the seller.", "An exchange is available only when the listing qualifies and the identical item remains available."),
    "seller_claim": ("For an unresolved third-party seller return or refund, the customer may be able to file an A-to-Z Guarantee claim.", "If a seller does not resolve an eligible item problem, the A-to-Z Guarantee offers a claim route."),
    "return_window": ("Return eligibility and its deadline depend on the product and seller, rather than membership status.", "Check the listing for the applicable return period; membership alone does not extend it."),
    "refund_method": ("A prepaid refund returns to the original payment source; a pay-on-delivery return offers eligible bank or balance options.", "Refund destination depends on how the purchase was paid for: original source for prepaid, available balance or bank choices for pay-on-delivery."),
    "refund_status": ("Check the refund in Your Orders or Amazon Pay transactions, then use the refund reference with the bank if it is late.", "Look up the return's refund status and reference number before asking the bank about a missing credit."),
    "refund_shipping": ("Return shipping reimbursement depends on fulfilment type and reason; eligible fulfilled orders may cover up to Rs. 100.", "The return-delivery charge is not always refundable; the seller and return reason determine eligibility."),
    "refund_partial": ("Only the affected item's paid amount, including its share of discounts, should be considered for a partial refund.", "A partial credit is based on the damaged item's actual paid price after applicable discounts."),
    "refund_upi": ("After an accepted return, a UPI refund goes back to the original payment source; posting may depend on the bank.", "The UPI credit is routed to the payment source used at checkout, and bank processing can add time."),
    "refund_cod": ("For pay-on-delivery purchases, choose an available bank transfer or Amazon Pay balance and track the status in Your Orders.", "A cash-on-delivery refund uses an eligible bank or account-balance option selected in the return flow."),
    "refund_coupon": ("Refunds cover the amount paid after discounts; a used promotional coupon is not automatically restored.", "The returned payment excludes the coupon's discount, and reissuing the offer depends on its terms."),
    "refund_gift": ("The gift-card-paid portion of an eligible refund returns to the gift-card balance; other paid portions follow their payment routes.", "A voucher-funded part is restored to the eligible balance, while any other payment follows its own refund method."),
    "delay": ("Check tracking and allow the stated delay window; contact support if there is no update after that period.", "Review the order's latest tracking and ask support for help if the expected follow-up window passes without news."),
    "delay_comp": ("Late-delivery compensation depends on a qualifying delivery guarantee, not delay alone.", "A shipping-fee remedy requires an eligible guaranteed delivery promise and its conditions."),
    "escalation": ("Ask Customer Service for a senior-agent review and include the earlier case reference and unresolved issue.", "Request supervisor escalation with the original support case and a short explanation of what remains unresolved."),
    "invoice": ("An eligible seller-issued GST invoice can be downloaded from Your Orders when available.", "Open the order's invoice option; GST details appear if the seller supplied an eligible tax invoice."),
    "languages": ("Customers can select an available Indian language in help or request a callback in that language.", "The help language switcher and callback options provide supported Indian-language assistance."),
    "cod_limit": ("The indexed policies do not specify a universal cash-on-delivery order limit; check the checkout options for this order.", "A general pay-on-delivery value ceiling cannot be confirmed from the available policy; verify eligibility at checkout."),
    "damaged": ("Report damage within the item's shown return window and provide photos if requested for an eligibility review.", "Open an issue for the damaged delivery promptly and keep item and packaging images ready."),
    "nonreturnable": ("Some opened hygiene products are marked non-returnable, but damage or a wrong item can still be reviewed by support.", "Check the listing's return restriction; report a defective or incorrect personal-care item for case review."),
    "out_of_scope": ("This request falls outside order support and should be directed to a suitable specialist.", "Order support cannot provide investment advice; use a qualified source for that topic."),
    "warranty": ("A defective device after its return period may qualify for a separate warranty claim with the invoice.", "Check the product warranty and keep its purchase invoice for service or replacement review."),
    "store_credit": ("Refund destinations depend on the original payment method and options offered in the return flow.", "A switch to store balance is not guaranteed; review the available refund methods for the order."),
}

VALIDATION = {
    106:"greeting",107:"cancel_before",108:"wrong_item",109:"cancel_seller",110:"return_window",111:"cancel_auto",
    112:"wrong_item",113:"greeting",114:"cancel_before",115:"greeting",116:"store_credit",117:"replacement",
    118:"cancel_partial",119:"languages",120:"replacement",121:"replacement",122:"delay",123:"delay_comp",
    124:"refund_status",125:"cancel_partial",126:"cancel_partial",127:"delay",
}
TEST = {
    128:"greeting",129:"escalation",130:"cancel_before",131:"greeting",132:"greeting",133:"wrong_item",
    134:"wrong_item",135:"refund_status",136:"escalation",137:"replacement",138:"refund_method",
    139:"wrong_item",140:"languages",141:"cancel_before",142:"refund_status",143:"greeting",
    144:"cod_limit",145:"greeting",146:"wrong_item",147:"languages",148:"invoice",149:"refund_method",
    150:"cancel_partial",167:"refund_partial",168:"damaged",169:"refund_cod",170:"refund_upi",
    171:"delay_comp",172:"invoice",173:"escalation",174:"nonreturnable",175:"refund_coupon",
    176:"refund_gift",177:"cancel_before",178:"out_of_scope",
}

def clean():
    for name, mapping, variant in (("validation", VALIDATION, 0), ("test", TEST, 1)):
        path = DATA / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if {row["id"] for row in rows} != set(mapping):
            raise ValueError(f"{name} IDs differ from the curated reference map")
        for row in rows:
            row["query"] = QUERY_FIXES.get(row["id"], row["query"])
            row["answer"] = REFERENCES[mapping[row["id"]]][variant]
            if mapping[row["id"]] == "escalation":
                row["intent"] = "escalation"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        print(f"Cleaned {len(rows)} {name} rows")

if __name__ == "__main__":
    clean()
