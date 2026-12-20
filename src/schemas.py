from typing import Literal
from pydantic import BaseModel, Field


class RouterDecision(BaseModel):
    intent: Literal["refund", "wrong_item", "cancellation", "delay", "policy", "other"] = Field(
        description="Classified intent of the customer request."
    )
    order_id: str | None = Field(
        default=None,
        description="Extracted order ID like ORD10023 if mentioned, else None.",
    )
    needs_rag: bool = Field(
        default=True,
        description="Whether company policy documents should be retrieved.",
    )
    needs_order_lookup: bool = Field(
        default=False,
        description="Whether the order database should be queried.",
    )
    needs_refund_action: bool = Field(
        default=False,
        description="Whether the user is explicitly requesting a refund, replacement, or cancellation payout.",
    )


class HallucinationGrade(BaseModel):
    is_grounded: bool = Field(
        description="True if the proposed answer is directly supported by the retrieved policy and order facts; False if unsupported or fabricated."
    )
    reason: str = Field(
        description="One-sentence explanation of why the answer passed or failed groundedness."
    )


class AgentResponse(BaseModel):
    decision: Literal[
        "refund_approved",
        "refund_pending_human_approval",
        "info_provided",
        "escalated_to_support",
        "denied_outside_policy",
    ] = Field(description="Final resolution decision.")
    summary: str = Field(
        description="Clear, polite, concise response to the customer based only on retrieved facts."
    )
    order_id: str | None = Field(
        default=None,
        description="Order ID referenced in the response, if any.",
    )
    refund_amount_inr: float = Field(
        default=0.0,
        description="Refund amount in INR if applicable, otherwise 0.0.",
    )
    policy_citations: list[str] = Field(
        default_factory=list,
        description="List of policy IDs used, e.g. ['POL-002', 'POL-007'].",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence between 0.0 and 1.0 based on how well evidence matched.",
    )
