"""
InsightObject — the core data structure for SD2SR+ insights.
Every finding in the system is wrapped in one of these.
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class InsightObject:
    """
    A single, evidence-linked insight.

    Attributes
    ----------
    title : short display heading
    claim : one-sentence finding
    evidence : dict of supporting data (metric names → values/tables)
    recommendation : actionable next step
    confidence : "High" | "Medium" | "Low"
    section : which PDF section this belongs to
    sample_post_ids : optional post IDs that exemplify the finding
    """
    title: str
    claim: str
    evidence: dict
    recommendation: str
    confidence: str = "Medium"
    section: str = "Content Performance"
    sample_post_ids: list[str] = field(default_factory=list)

    def confidence_color(self) -> str:
        return {"High": "#2ecc71", "Medium": "#f39c12", "Low": "#e74c3c"}.get(
            self.confidence, "#95a5a6"
        )

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "claim": self.claim,
            "evidence": self.evidence,
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "section": self.section,
        }
