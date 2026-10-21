"""Evidence-based grouping of related UNSW-NB15 traffic records.

This module deliberately does not infer an attack sequence or causal links.  It
uses only fields that exist in the supplied dataframe and attaches an explicit
reason to every relationship it returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


CATEGORICAL_LINK_FIELDS = ("attack_cat", "proto", "service", "state")
CONTEXT_FIELDS = (
    "ct_srv_src", "ct_srv_dst", "ct_src_ltm", "ct_dst_ltm",
    "ct_dst_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
)
TRAFFIC_FIELDS = ("dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload")
TIMESTAMP_CANDIDATES = ("stime", "Stime", "ltime", "Ltime", "timestamp", "time")


@dataclass(frozen=True)
class StorylineResult:
    seed: pd.Series
    related: pd.DataFrame
    evidence: pd.DataFrame
    relationships: pd.DataFrame
    timestamp_column: str | None
    schema_note: str


def _usable_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
    return [column for column in columns if column in df.columns]


def find_reliable_timestamp(df: pd.DataFrame) -> str | None:
    """Return a usable time field only when it is substantially populated.

    Numeric UNSW fields such as IDs are intentionally not considered times.
    """
    for column in TIMESTAMP_CANDIDATES:
        if column not in df.columns:
            continue
        parsed = pd.to_datetime(df[column], errors="coerce", utc=True)
        if parsed.notna().mean() >= 0.95 and parsed.nunique() > 1:
            return column
    return None


def available_schema_note(df: pd.DataFrame, timestamp_column: str | None) -> str:
    fields = ", ".join(_usable_columns(df, CATEGORICAL_LINK_FIELDS + CONTEXT_FIELDS))
    if timestamp_column:
        return f"Relationships use available fields: {fields}. Ordered by `{timestamp_column}`."
    return (
        f"Relationships use available fields: {fields}. No reliable timestamp field is present, "
        "so the evidence set is intentionally unordered; record IDs are identifiers, not time."
    )


def _format_value(value: Any) -> str:
    return "missing" if pd.isna(value) else str(value)


def _comparison_evidence(seed: pd.Series, row: pd.Series, link_fields: list[str]) -> tuple[int, list[str]]:
    score = 0
    evidence: list[str] = []
    weights = {"attack_cat": 4, "proto": 2, "service": 2, "state": 1}
    for field in link_fields:
        if pd.isna(seed[field]) or pd.isna(row[field]) or seed[field] != row[field]:
            continue
        score += weights.get(field, 1)
        evidence.append(f"same {field} ({_format_value(row[field])})")

    for field in _usable_columns(pd.DataFrame([seed, row]), CONTEXT_FIELDS):
        if pd.isna(seed[field]) or pd.isna(row[field]):
            continue
        if seed[field] == row[field] and seed[field] > 0:
            score += 1
            evidence.append(f"same {field} ({_format_value(row[field])})")
    return score, evidence


def reconstruct_storyline(df: pd.DataFrame, seed_id: Any, max_related: int = 40) -> StorylineResult:
    """Return suspicious records linked to a selected record with row-level evidence.

    A related record must share at least two available categorical traffic
    characteristics. This avoids treating every record in a broad category as
    a relationship.
    """
    if df.empty:
        raise ValueError("The dataset contains no records.")
    if "id" not in df.columns:
        raise ValueError("A record identifier column (`id`) is required to select evidence.")
    match = df[df["id"].astype(str) == str(seed_id)]
    if match.empty:
        raise ValueError(f"No record with id {seed_id!r} was found.")

    seed = match.iloc[0]
    link_fields = _usable_columns(df, CATEGORICAL_LINK_FIELDS)
    if not link_fields:
        raise ValueError("No supported traffic fields are available for evidence linking.")

    suspicious = df.copy()
    if "label" in suspicious.columns:
        suspicious = suspicious[pd.to_numeric(suspicious["label"], errors="coerce").fillna(0) == 1]
    suspicious = suspicious[suspicious.index != seed.name]

    # Score candidates with vectorized comparisons so reconstruction remains
    # responsive on the full 175k-row UNSW-NB15 file.
    match_counts = pd.Series(0, index=suspicious.index, dtype="int64")
    relationship_score = pd.Series(0, index=suspicious.index, dtype="int64")
    weights = {"attack_cat": 4, "proto": 2, "service": 2, "state": 1}
    for field in link_fields:
        matches = suspicious[field].notna() & pd.notna(seed[field]) & (suspicious[field] == seed[field])
        match_counts = match_counts + matches.astype("int64")
        relationship_score = relationship_score + matches.astype("int64") * weights.get(field, 1)
    for field in _usable_columns(df, CONTEXT_FIELDS):
        matches = suspicious[field].notna() & pd.notna(seed[field]) & (suspicious[field] == seed[field]) & (suspicious[field] > 0)
        relationship_score = relationship_score + matches.astype("int64")

    candidate_mask = match_counts >= 2
    top_indices = relationship_score[candidate_mask].sort_values(ascending=False, kind="stable").head(max_related).index
    selected = []
    for index in top_indices:
        row = df.loc[index]
        score, reasons = _comparison_evidence(seed, row, link_fields)
        selected.append({"_index": index, "relationship_score": score, "evidence": "; ".join(reasons)})
    related = pd.DataFrame([df.loc[item["_index"]] for item in selected]) if selected else df.iloc[0:0].copy()
    evidence_rows = []
    for item in selected:
        row = df.loc[item["_index"]]
        evidence_rows.append({
            "Seed record": seed["id"], "Related record": row["id"],
            "Relationship score": item["relationship_score"], "Evidence": item["evidence"],
        })
    evidence = pd.DataFrame(evidence_rows, columns=["Seed record", "Related record", "Relationship score", "Evidence"])

    relationship_rows = [{"From": str(seed["id"]), "To": str(item["Related record"]), "Evidence": item["Evidence"]}
                         for item in evidence_rows]
    relationships = pd.DataFrame(relationship_rows, columns=["From", "To", "Evidence"])
    timestamp_column = find_reliable_timestamp(df)
    if timestamp_column and not related.empty:
        related = related.assign(_story_time=pd.to_datetime(related[timestamp_column], errors="coerce", utc=True)).sort_values("_story_time")
    return StorylineResult(seed, related, evidence, relationships, timestamp_column, available_schema_note(df, timestamp_column))


def report_context(result: StorylineResult, max_events: int = 15) -> str:
    """Serialize only supplied evidence for an LLM prompt."""
    fields = _usable_columns(pd.DataFrame([result.seed]), ("id",) + CATEGORICAL_LINK_FIELDS + TRAFFIC_FIELDS + CONTEXT_FIELDS + ("label",))
    seed_data = {field: _format_value(result.seed[field]) for field in fields}
    events = result.related.head(max_events)
    event_data = events[fields].fillna("missing").to_dict(orient="records") if not events.empty else []
    return (
        f"Schema limitation: {result.schema_note}\n"
        f"Seed record: {seed_data}\n"
        f"Relationship evidence: {result.evidence.head(max_events).to_dict(orient='records')}\n"
        f"Related records: {event_data}"
    )
