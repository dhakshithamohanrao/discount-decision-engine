"""What the API accepts and returns."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from engine.service import PlanRequest


class PlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {"budget_eur": 20000}})

    budget_eur: float = Field(ge=0, le=1e9, allow_inf_nan=False, description="Never exceeded")
    margin_factor: float = Field(1.0, gt=0, le=5, description="1.1 = orders earn 10% more")
    vouchers_eur: list[float] = Field([5, 10, 15], min_length=1, max_length=10)
    max_contacts: int | None = Field(None, ge=0)
    min_margin_after_voucher_eur: float = Field(0.0, ge=0, allow_inf_nan=False)
    excluded_customers: list[int] = Field([], description="Never contacted, e.g. opted out")
    control_share: float = Field(0.1, ge=0.01, le=0.5, description="Random share held back")

    approach: Literal["two_step", "profit_trained"] = Field(
        "two_step", description="Which model values the vouchers"
    )

    def to_request(self) -> PlanRequest:
        data = self.model_dump()
        data["vouchers_eur"] = tuple(sorted(set(data["vouchers_eur"])))
        data["excluded_customers"] = tuple(sorted(set(data["excluded_customers"])))
        return PlanRequest(**data)


class Interval(BaseModel):
    value: float
    low: float
    high: float


class AlternativeOutput(BaseModel):
    name: str
    contacts: int
    expected_cost_eur: float
    expected_profit_eur: Interval
    within_budget: bool


class PlanOutput(BaseModel):
    id: str
    created_at: str
    model_version: str
    data_layer: str
    rules: dict
    recommended: bool
    reason: str
    expected_cost_eur: float
    expected_profit_eur: Interval
    budget_price: float
    contacts: int
    vouchers: dict[str, int]
    control_group: int
    alternatives: list[AlternativeOutput]
    status: str
    approved_by: str | None
    approved_at: str | None


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approver: str = Field(min_length=1, max_length=100, pattern=r"\S")
