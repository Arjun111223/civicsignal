"""Typed records that flow through the CivicSignal pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

ISSUE_CATEGORIES: tuple = (
    "garbage_collection",
    "sewage_overflow",
    "water_supply",
    "street_light",
    "road_pothole",
    "drainage_waterlogging",
    "stray_animals",
    "illegal_dumping",
    "public_toilet",
    "water_leakage",
    "tree_hazard",
    "noise_construction",
)

#: Which municipal department owns each category (used for routing hints).
DEPARTMENT_BY_CATEGORY: Dict[str, str] = {
    "garbage_collection": "Solid Waste Management",
    "illegal_dumping": "Solid Waste Management",
    "sewage_overflow": "Sewerage",
    "public_toilet": "Sanitation",
    "water_supply": "Water Supply",
    "water_leakage": "Water Supply",
    "street_light": "Electrical",
    "road_pothole": "Roads & Pavements",
    "drainage_waterlogging": "Storm Water Drainage",
    "stray_animals": "Veterinary & Animal Welfare",
    "tree_hazard": "Garden & Tree Authority",
    "noise_construction": "Encroachment & Building Permission",
}

STATUS_VALUES: tuple = ("open", "in_progress", "resolved", "reopened")


@dataclass
class Complaint:
    """A single citizen grievance as it arrives from the intake channel."""

    complaint_id: str
    text: str
    language: str  # en | hi | mr
    created_at: datetime
    latitude: float
    longitude: float
    ward: str
    reported_locality: str
    channel: str = "app"
    citizen_id: Optional[str] = None
    status: str = "open"
    resolved_at: Optional[datetime] = None
    # --- ground truth, present only in the synthetic corpus --------------- #
    gt_problem_id: Optional[str] = None
    gt_category: Optional[str] = None
    gt_severity: Optional[str] = None
    gt_is_persistent: Optional[bool] = None
    # --- enrichment added by the pipeline --------------------------------- #
    entities: Dict[str, List[str]] = field(default_factory=dict)
    normalized_text: str = ""
    predicted_category: Optional[str] = None
    predicted_severity: Optional[str] = None
    cluster_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        for key in ("created_at", "resolved_at"):
            value = payload.get(key)
            payload[key] = value.isoformat() if isinstance(value, datetime) else value
        return payload


@dataclass
class ResolutionEvent:
    """A municipal action closing one or more complaints in an area."""

    event_id: str
    complaint_id: str
    closed_at: datetime
    action: str
    crew: str

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["closed_at"] = self.closed_at.isoformat()
        return payload


@dataclass
class RecurrenceEpisode:
    """One "fixed, then broke again" cycle inside a problem cluster."""

    episode_index: int
    resolved_at: datetime
    first_repeat_at: datetime
    days_to_recur: float
    repeat_complaint_ids: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "resolved_at": self.resolved_at.isoformat(),
            "first_repeat_at": self.first_repeat_at.isoformat(),
            "days_to_recur": round(self.days_to_recur, 2),
            "repeat_complaint_ids": list(self.repeat_complaint_ids),
        }


@dataclass
class ProblemCluster:
    """A discovered *persistent problem*: the pipeline's unit of output."""

    cluster_id: int
    label: str
    category: str
    department: str
    complaint_ids: List[str]
    size: int
    centroid_lat: float
    centroid_lon: float
    radius_m: float
    wards: List[str]
    localities: List[str]
    languages: Dict[str, int]
    first_seen: datetime
    last_seen: datetime
    span_days: float
    distinct_citizens: int
    n_resolutions: int
    n_open: int
    oldest_open_days: float
    open_days_total: float
    severity_mix: Dict[str, int] = field(default_factory=dict)
    severity_score: float = 0.0
    episodes: List[RecurrenceEpisode] = field(default_factory=list)
    repeat_failure_rate: float = 0.0
    mean_days_to_recur: Optional[float] = None
    inter_arrival_days: float = 0.0
    burst_count: int = 0
    trend_slope: float = 0.0
    is_recurring: bool = False
    #: Reported to administrators as a persistent problem: either an observed
    #: repeat failure, or a Persistence Index above the configured threshold.
    is_persistent_problem: bool = False
    anomaly_score: float = 0.0
    persistence_index: float = 0.0
    component_scores: Dict[str, float] = field(default_factory=dict)
    component_weights: Dict[str, float] = field(default_factory=dict)
    summary: str = ""
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    cohesion: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["first_seen"] = self.first_seen.isoformat()
        payload["last_seen"] = self.last_seen.isoformat()
        payload["episodes"] = [e.to_dict() for e in self.episodes]
        return payload
