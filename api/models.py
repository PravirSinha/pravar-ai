from typing import Optional
from pydantic import BaseModel


class Holding(BaseModel):
    fund_id: str
    fund_name: str
    weight_pct: float = 0.0
    current_value_inr: Optional[float] = None
    weighted_exposure_pct: Optional[float] = None


class Recommendation(BaseModel):
    fund_id: str
    fund_name: str
    action: str
    rationale: str


class RMCard(BaseModel):
    investor_id: str
    investor_name: str
    risk_profile: Optional[str] = None
    exposure_pct: float
    affected_holdings: list[Holding]
    # Investor profile fields (populated from graph traversal)
    age: Optional[int] = None
    life_stage: Optional[str] = None
    portfolio_value_inr: Optional[float] = None
    # Event context fields
    event_direction: Optional[str] = None
    event_severity: Optional[str] = None
    cio_views: Optional[list[str]] = None
    # Legacy fields — kept for API compatibility, always empty now
    event_summary: str = ""
    recommendations: list[Recommendation] = []
    rm_message: str = ""
    generated_at: str = ""
    eval_score: Optional[float] = None
    output_warnings: Optional[list[str]] = None


class ImpactResponse(BaseModel):
    event_text: str
    affected_investor_count: int
    rm_cards: list[RMCard]
    sectors: Optional[dict] = None


class Message(BaseModel):
    role: str
    content: str


class CopilotRequest(BaseModel):
    messages: list[Message]
    investor_id: Optional[str] = None


class CopilotResponse(BaseModel):
    response: str


class NewsEvent(BaseModel):
    title: str
    description: str
    source: str
    published_at: str
    url: str


class InvestorSummary(BaseModel):
    investor_id: str
    name: str
    risk_profile: str
    age: int
    life_stage: str
    portfolio_value_inr: float
    holding_count: int


class EvalResult(BaseModel):
    run_id: str
    timestamp: str
    total_examples: int
    unit_test_pass_rate: float
    avg_judge_score: float
    constraint_violations: int
    meets_all_thresholds: bool
    per_example_results: list[dict]
