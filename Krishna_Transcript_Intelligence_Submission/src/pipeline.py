"""
Transcript Intelligence Pipeline

Run:
    python src/pipeline.py --dataset dataset --out output

This pipeline processes meeting folders,
categorizes transcripts by theme, analyzes sentiment across call types, and generates
additional stakeholder insights such as risk flags, action items, decisions, speaker analytics,
entities, topics, and relationship records.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

CALL_TYPE_PATTERNS: Dict[str, str] = {
    "support": r"support|case\s*#?|ticket|issue|bug|error|timeout|slow|latency|outage|down|urgent|escalation|root cause|incident|not working|failure|alerts not firing",
    "external": r"customer|client|renewal|qbr|roadmap|adoption|feedback|contract|pricing|stakeholder|account|deployment|implementation|expansion|commercial",
    "internal": r"standup|sprint|planning|retro|postmortem|all hands|internal|engineering|release|backlog|cross-team|sync|audit preparation|war room",
}

THEME_KEYWORDS: Dict[str, List[str]] = {
    "Incident / outage risk": ["outage", "escalation", "root cause", "incident", "impact", "down", "slow", "timeout", "latency", "failure", "failed", "not firing", "urgent", "blocked", "war room"],
    "Compliance and audit": ["soc 2", "soc2", "hipaa", "compliance", "audit", "retention", "evidence", "policy", "regulatory", "gdpr", "security review", "compliance review"],
    "Renewal / account health": ["renewal", "qbr", "pricing", "contract", "adoption", "churn", "expansion", "stakeholder", "commercial", "account health", "exec sponsor"],
    "Product feedback / roadmap": ["roadmap", "feedback", "feature", "connector", "integration", "ui", "workflow", "export", "dashboard", "module", "enhancement", "request"],
    "Engineering delivery": ["sprint", "standup", "deployment", "ga", "release", "backlog", "ticket", "engineering", "rollout", "merge", "api", "implementation"],
    "Competitive intelligence": ["competitive", "competitor", "sentinelshield", "vaultedge", "cybernova", "fortiguard", "pricing pressure", "competitive matrix"],
}

RISK_KEYWORDS: Dict[str, int] = {
    "outage": 5, "down": 5, "urgent": 4, "escalation": 4, "blocked": 4,
    "failure": 4, "failed": 4, "timeout": 3, "latency": 3, "slow": 3,
    "customer impact": 5, "root cause": 3, "not working": 4, "missed": 2,
    "delay": 2, "risk": 3, "churn": 5, "not firing": 4,
}

DECISION_PATTERNS = [
    r"\bwe decided\b", r"\bdecision is\b", r"\bthe decision\b", r"\bwe agreed\b",
    r"\bagreed to\b", r"\bapproved\b", r"\bconfirmed\b", r"\bwe will move forward\b",
    r"\bwe are going to\b", r"\blet'?s proceed\b", r"\bwe should go with\b",
]

ACTION_PATTERNS = [
    r"\baction item\b", r"\bnext step\b", r"\bfollow up\b", r"\bwill\b",
    r"\bneed to\b", r"\bneeds to\b", r"\bshould\b", r"\bowner\b",
    r"\bby next\b", r"\bdue\b", r"\bbefore eod\b", r"\btomorrow\b",
]

STOPWORDS = set("""
the and for that this with from have will would there their about into they them then than been were was are you your our out not can all any but get got had has its she him her his who what when where why how just like also really very need needs going think know make sure today tomorrow yesterday meeting call okay yeah yep um uh a an to of in on at by as is it be we i me my us so if or do did done doing over under before after during probably actually kind sort little maybe let's
""".split())


def read_json(path: Path, default: Optional[Any] = None) -> Any:
    """Read JSON safely. Missing or malformed optional files return a default value."""
    if default is None:
        default = {}
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        return default


def write_json(path: Path, payload: Any) -> None:
    """Write JSON with indentation so reviewers can inspect it easily."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def normalize_whitespace(value: Any) -> str:
    """Convert a value to text and collapse repeated spaces/newlines."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def iter_meeting_folders(dataset_dir: Path) -> Iterable[Path]:
    """Yield valid meeting folders and skip files such as .DS_Store."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")
    for folder in sorted(dataset_dir.iterdir()):
        if folder.is_dir() and (folder / "transcript.json").exists():
            yield folder


def extract_transcript_items(payload: Any) -> List[Dict[str, Any]]:
    """Normalize possible transcript schemas into a list of utterance dictionaries."""
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ["data", "transcript", "sentences", "utterances", "items"]:
            if isinstance(payload.get(key), list):
                return [x for x in payload[key] if isinstance(x, dict)]
    return []


def first_existing(item: Dict[str, Any], keys: List[str], default: Any = "") -> Any:
    """Return the first populated field from a list of possible field names."""
    for key in keys:
        value = item.get(key)
        if value not in [None, ""]:
            return value
    return default


def get_sentence(item: Dict[str, Any]) -> str:
    """Extract sentence text from one transcript turn."""
    return normalize_whitespace(first_existing(item, ["sentence", "text", "content", "utterance", "transcript"], ""))


def get_speaker(item: Dict[str, Any]) -> str:
    """Extract speaker name from one transcript turn."""
    return normalize_whitespace(first_existing(item, ["speaker_name", "speakerName", "speaker", "name", "speaker_name", "participantName"], "Unknown Speaker"))


def get_sentiment(item: Dict[str, Any]) -> str:
    """Normalize sentiment label into positive/negative/neutral."""
    sentiment = normalize_whitespace(first_existing(item, ["sentimentType", "sentiment", "sentiment_type"], "neutral")).lower()
    return sentiment if sentiment in {"positive", "negative", "neutral"} else "neutral"


def extract_participants(meeting_info: Dict[str, Any], transcript_items: List[Dict[str, Any]]) -> List[str]:
    """Use meeting metadata participants first, then fall back to transcript speakers."""
    participants: List[str] = []
    for field in ["allEmails", "participants", "attendees", "emails", "invitees"]:
        value = meeting_info.get(field)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    participants.append(item)
                elif isinstance(item, dict):
                    participants.append(str(first_existing(item, ["email", "name", "displayName", "speakerName"], "")))
    if not participants:
        participants = [get_speaker(item) for item in transcript_items]
    return sorted({normalize_whitespace(p) for p in participants if normalize_whitespace(p)})


def classify_call_type(title: str, summary: str, transcript_text: str) -> str:
    """Classify as support, external, or internal using explainable keyword patterns."""
    text = f"{title} {summary} {transcript_text[:3000]}".lower()
    scores = {label: len(re.findall(pattern, text)) for label, pattern in CALL_TYPE_PATTERNS.items()}
    return max(scores, key=scores.get) if max(scores.values()) > 0 else "external"


def classify_theme(title: str, summary: str, transcript_text: str) -> Tuple[str, Dict[str, int]]:
    """Assign one primary business theme and retain scores for explainability."""
    text = f"{title} {summary} {transcript_text[:7000]}".lower()
    scores = {theme: sum(text.count(k.lower()) for k in keywords) for theme, keywords in THEME_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return (best if scores[best] > 0 else "General business discussion"), scores


def calculate_risk_score(text: str) -> Tuple[int, str]:
    """Flag operational/account risk based on weighted issue and escalation language."""
    clean = text.lower()
    score = sum(clean.count(keyword) * weight for keyword, weight in RISK_KEYWORDS.items())
    if score >= 15:
        return score, "High"
    if score >= 6:
        return score, "Medium"
    if score > 0:
        return score, "Low"
    return score, "None"


def extract_keywords(text: str, top_n: int = 15) -> List[Tuple[str, int]]:
    """Extract recurring keyword topics using a transparent frequency baseline."""
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", text.lower())
    words = [w for w in words if w not in STOPWORDS and not w.isdigit()]
    return collections.Counter(words).most_common(top_n)


def extract_decisions(transcript_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract candidate decision sentences for decision-history analysis."""
    rows = []
    for idx, item in enumerate(transcript_items):
        sentence = get_sentence(item)
        if sentence and any(re.search(p, sentence.lower()) for p in DECISION_PATTERNS):
            rows.append({"utterance_index": idx, "speaker": get_speaker(item), "decision_text": sentence})
    return rows


def parse_summary_action(action: Any) -> Dict[str, Any]:
    """Normalize one summary action item into owner/action text."""
    if isinstance(action, dict):
        return {
            "owner": normalize_whitespace(first_existing(action, ["owner", "assignee", "person", "speaker"], "")),
            "action_item": normalize_whitespace(first_existing(action, ["actionItem", "action", "text", "description", "task"], "")),
        }
    text = normalize_whitespace(action)
    owner, action_text = "", text
    # Many actions look like "Jordan Whitfield: update the deck".
    if ":" in text and len(text.split(":", 1)[0]) <= 60:
        owner, action_text = text.split(":", 1)
    return {"owner": normalize_whitespace(owner), "action_item": normalize_whitespace(action_text)}


def extract_action_items(transcript_items: List[Dict[str, Any]], summary_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract action items from summary.json and transcript sentences."""
    rows: List[Dict[str, Any]] = []
    for action in summary_info.get("actionItems", []) if isinstance(summary_info.get("actionItems"), list) else []:
        parsed = parse_summary_action(action)
        if parsed["action_item"]:
            rows.append({"source": "summary", "utterance_index": None, **parsed})
    for idx, item in enumerate(transcript_items):
        sentence = get_sentence(item)
        if sentence and any(re.search(p, sentence.lower()) for p in ACTION_PATTERNS):
            rows.append({"source": "transcript", "utterance_index": idx, "owner": get_speaker(item), "action_item": sentence})
    seen, deduped = set(), []
    for row in rows:
        key = (row.get("owner", "").lower(), row.get("action_item", "").lower())
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    return deduped


def extract_entities(text: str, participants: List[str]) -> List[Dict[str, str]]:
    """Extract lightweight entities without external NLP dependencies."""
    rows = [{"entity": p, "entity_type": "PERSON_OR_PARTICIPANT"} for p in participants]
    known_terms = {
        "AWS": "TECHNOLOGY", "Azure": "TECHNOLOGY", "GCP": "TECHNOLOGY", "API": "TECHNOLOGY",
        "SOC 2": "COMPLIANCE", "SOC2": "COMPLIANCE", "HIPAA": "COMPLIANCE", "GDPR": "COMPLIANCE", "QBR": "BUSINESS_PROCESS",
        "Detect": "PRODUCT", "Protect": "PRODUCT", "Comply": "PRODUCT", "LogVault": "PRODUCT_OR_CONNECTOR",
    }
    for term, label in known_terms.items():
        if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
            rows.append({"entity": term, "entity_type": label})
    for phrase, _ in collections.Counter(re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}\b", text[:9000])).most_common(25):
        if phrase.lower() not in STOPWORDS and len(phrase) >= 3:
            rows.append({"entity": phrase, "entity_type": "NAMED_TERM"})
    seen, out = set(), []
    for r in rows:
        key = (r["entity"].lower(), r["entity_type"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def build_speaker_rows(meeting_id: str, transcript_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build speaker-level participation and sentiment metrics."""
    stats: Dict[str, Dict[str, Any]] = {}
    for item in transcript_items:
        speaker, sentence, sentiment = get_speaker(item), get_sentence(item), get_sentiment(item)
        if speaker not in stats:
            stats[speaker] = {"meeting_id": meeting_id, "speaker": speaker, "utterances": 0, "word_count": 0, "positive_turns": 0, "negative_turns": 0, "neutral_turns": 0}
        stats[speaker]["utterances"] += 1
        stats[speaker]["word_count"] += len(re.findall(r"\w+", sentence))
        stats[speaker][f"{sentiment}_turns"] += 1
    rows = []
    for row in stats.values():
        total = row["utterances"] or 1
        row["positive_pct"] = round(row["positive_turns"] / total, 4)
        row["negative_pct"] = round(row["negative_turns"] / total, 4)
        row["neutral_pct"] = round(row["neutral_turns"] / total, 4)
        row["speaker_sentiment_score"] = round((row["positive_turns"] - row["negative_turns"]) / total, 4)
        rows.append(row)
    return rows


def build_relationships(meeting_id: str, participants: List[str], theme: str, actions: List[Dict[str, Any]], decisions: List[Dict[str, Any]], entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Create a lightweight relationship table for graph-style analysis."""
    rows = []
    for p in participants:
        rows.append({"meeting_id": meeting_id, "source": p, "relationship": "participated_in", "target": meeting_id})
        rows.append({"meeting_id": meeting_id, "source": p, "relationship": "associated_with_theme", "target": theme})
    for a in actions:
        rows.append({"meeting_id": meeting_id, "source": a.get("owner") or "Unknown Owner", "relationship": "owns_action_item", "target": a.get("action_item", "")})
    for d in decisions:
        rows.append({"meeting_id": meeting_id, "source": d.get("speaker") or "Unknown Speaker", "relationship": "stated_decision", "target": d.get("decision_text", "")})
    for e in entities:
        rows.append({"meeting_id": meeting_id, "source": meeting_id, "relationship": "mentions", "target": e.get("entity", "")})
    return rows


def process_single_meeting(folder: Path) -> Dict[str, Any]:
    """Process one meeting and return meeting, speaker, action, decision, entity, topic, and relationship outputs."""
    meeting_info = read_json(folder / "meeting-info.json", {})
    summary_info = read_json(folder / "summary.json", {})
    transcript_items = extract_transcript_items(read_json(folder / "transcript.json", {}))
    meeting_id = normalize_whitespace(meeting_info.get("meetingId") or folder.name)
    title = normalize_whitespace(meeting_info.get("title") or meeting_id)
    summary = normalize_whitespace(summary_info.get("summary", ""))
    participants = extract_participants(meeting_info, transcript_items)
    sentences = [get_sentence(x) for x in transcript_items if get_sentence(x)]
    transcript_text = normalize_whitespace(" ".join(sentences))
    counts = collections.Counter(get_sentiment(x) for x in transcript_items)
    total_turns = sum(counts.values()) or 1
    pos, neg, neu = counts["positive"], counts["negative"], counts["neutral"]
    call_type = classify_call_type(title, summary, transcript_text)
    theme, theme_scores = classify_theme(title, summary, transcript_text)
    risk_score, risk_level = calculate_risk_score(f"{title} {summary} {transcript_text}")
    keywords = extract_keywords(f"{title} {summary} {transcript_text}")
    decisions = extract_decisions(transcript_items)
    actions = extract_action_items(transcript_items, summary_info)
    entities = extract_entities(transcript_text, participants)
    meeting_row = {
        "meeting_id": meeting_id,
        "title": title,
        "start_time": meeting_info.get("startTime", ""),
        "duration_minutes": meeting_info.get("duration", None),
        "participant_count": len(participants),
        "participants": "; ".join(participants),
        "summary": summary,
        "call_type": call_type,
        "primary_theme": theme,
        "theme_score_detail": json.dumps(theme_scores),
        "utterance_count": len(transcript_items),
        "word_count": len(re.findall(r"\w+", transcript_text)),
        "positive_turns": pos,
        "negative_turns": neg,
        "neutral_turns": neu,
        "positive_pct": round(pos / total_turns, 4),
        "negative_pct": round(neg / total_turns, 4),
        "neutral_pct": round(neu / total_turns, 4),
        "sentiment_score": round((pos - neg) / total_turns, 4),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "action_item_count": len(actions),
        "decision_count": len(decisions),
        "entity_count": len(entities),
        "top_keywords": "; ".join([f"{w}:{c}" for w, c in keywords]),
        "transcript_preview": transcript_text[:1000],
        "transcript_text": transcript_text,
    }
    return {
        "meeting": meeting_row,
        "speakers": build_speaker_rows(meeting_id, transcript_items),
        "actions": actions,
        "decisions": decisions,
        "entities": entities,
        "topics": keywords,
        "relationships": build_relationships(meeting_id, participants, theme, actions, decisions, entities),
    }


def build_pipeline_outputs(dataset_dir: Path) -> Dict[str, pd.DataFrame]:
    """Run the pipeline over every meeting folder and return output DataFrames."""
    buckets = {"meetings": [], "speakers": [], "actions": [], "decisions": [], "entities": [], "topics": [], "relationships": []}
    for folder in iter_meeting_folders(dataset_dir):
        result = process_single_meeting(folder)
        meeting = result["meeting"]
        buckets["meetings"].append(meeting)
        buckets["speakers"].extend(result["speakers"])
        for key, row_key in [("actions", "actions"), ("decisions", "decisions"), ("entities", "entities")]:
            for row in result[row_key]:
                buckets[key].append({"meeting_id": meeting["meeting_id"], "title": meeting["title"], "call_type": meeting["call_type"], "primary_theme": meeting["primary_theme"], **row})
        for keyword, count in result["topics"]:
            buckets["topics"].append({"meeting_id": meeting["meeting_id"], "title": meeting["title"], "call_type": meeting["call_type"], "primary_theme": meeting["primary_theme"], "keyword": keyword, "count": count})
        buckets["relationships"].extend(result["relationships"])
    return {k: pd.DataFrame(v) for k, v in buckets.items()}


def build_call_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize sentiment and risk by support/external/internal call type."""
    if df.empty:
        return pd.DataFrame()
    return df.groupby("call_type").agg(
        meetings=("meeting_id", "count"),
        avg_duration_minutes=("duration_minutes", "mean"),
        avg_participants=("participant_count", "mean"),
        avg_sentiment=("sentiment_score", "mean"),
        avg_negative_pct=("negative_pct", "mean"),
        avg_positive_pct=("positive_pct", "mean"),
        avg_actions=("action_item_count", "mean"),
        avg_decisions=("decision_count", "mean"),
        high_risk_meetings=("risk_level", lambda x: (x == "High").sum()),
    ).round(3).reset_index().sort_values("meetings", ascending=False)


def build_theme_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize themes identified across transcripts."""
    if df.empty:
        return pd.DataFrame()
    return df.groupby("primary_theme").agg(
        meetings=("meeting_id", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        avg_negative_pct=("negative_pct", "mean"),
        avg_actions=("action_item_count", "mean"),
        avg_decisions=("decision_count", "mean"),
        high_risk_meetings=("risk_level", lambda x: (x == "High").sum()),
    ).round(3).reset_index().sort_values(["meetings", "high_risk_meetings"], ascending=False)


def build_theme_examples(df: pd.DataFrame) -> pd.DataFrame:
    """Select examples that reviewers can inspect for each theme."""
    if df.empty:
        return pd.DataFrame()
    return df.sort_values(["primary_theme", "risk_score", "negative_pct"], ascending=[True, False, False]).groupby("primary_theme").head(3)[
        ["primary_theme", "meeting_id", "title", "call_type", "sentiment_score", "negative_pct", "risk_level", "summary", "transcript_preview"]
    ].reset_index(drop=True)


def build_stakeholder_insights(meetings_df: pd.DataFrame, actions_df: pd.DataFrame, decisions_df: pd.DataFrame, speakers_df: pd.DataFrame) -> List[Dict[str, str]]:
    """Create leadership-facing insight ideas required by the assessment."""
    high_risk = int((meetings_df["risk_level"] == "High").sum()) if not meetings_df.empty else 0
    top_theme = meetings_df["primary_theme"].value_counts().idxmax() if not meetings_df.empty else "Unknown"
    return [
        {"stakeholder": "Support Leadership", "insight": "High-risk transcript monitoring", "why_it_matters": f"{high_risk} meetings were flagged as high risk. These calls should feed escalation and incident review workflows.", "how_to_use": "Route high-risk support calls into weekly incident/account risk review."},
        {"stakeholder": "Product Management", "insight": "Theme and topic demand signals", "why_it_matters": f"The most frequent theme was '{top_theme}', indicating repeated demand or operational attention.", "how_to_use": "Use theme_summary.csv and top_topics.csv for roadmap and prioritization discussions."},
        {"stakeholder": "Engineering / CS", "insight": "Action item ownership", "why_it_matters": f"{len(actions_df)} action candidates were extracted, reducing follow-up loss after meetings.", "how_to_use": "Track action_items.csv by owner, meeting type, and risk level."},
        {"stakeholder": "Program / Engineering Leads", "insight": "Decision history", "why_it_matters": f"{len(decisions_df)} decision candidates were extracted to preserve why choices were made.", "how_to_use": "Use decisions.csv as a searchable decision log."},
        {"stakeholder": "People / Sales / Support Managers", "insight": "Speaker-level analytics", "why_it_matters": f"{len(speakers_df)} speaker-meeting records show participation and sentiment balance.", "how_to_use": "Review speaker_analysis.csv for meeting dynamics and customer tone."},
    ]


def build_executive_summary(meetings: pd.DataFrame, call_summary: pd.DataFrame, theme_summary: pd.DataFrame, insights: List[Dict[str, str]]) -> Dict[str, Any]:
    """Build a JSON executive summary for the deck and video demo."""
    if meetings.empty:
        return {"total_meetings": 0}
    worst_call = call_summary.sort_values("avg_negative_pct", ascending=False).head(1).to_dict("records")
    return {
        "total_meetings": int(len(meetings)),
        "themes_identified": int(meetings["primary_theme"].nunique()),
        "most_common_call_type": meetings["call_type"].value_counts().idxmax(),
        "most_common_theme": meetings["primary_theme"].value_counts().idxmax(),
        "average_sentiment_score": round(float(meetings["sentiment_score"].mean()), 3),
        "high_risk_meetings": int((meetings["risk_level"] == "High").sum()),
        "average_action_items": round(float(meetings["action_item_count"].mean()), 2),
        "highest_negative_call_type": worst_call[0] if worst_call else {},
        "recommended_focus_areas": [
            "Prioritize high-risk support/customer-impacting calls.",
            "Use recurring themes and topics as roadmap and reliability signals.",
            "Track extracted action items and decisions to improve accountability.",
            "Add embeddings/LLMs later for semantic discovery and nuanced labeling.",
        ],
        "stakeholder_insights": insights,
    }


def write_outputs(outputs: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    """Write CSV, JSON, and Excel outputs used by the deck and demo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meetings = outputs["meetings"]
    call_summary = build_call_type_summary(meetings)
    theme_summary = build_theme_summary(meetings)
    theme_examples = build_theme_examples(meetings)
    insights = build_stakeholder_insights(meetings, outputs["actions"], outputs["decisions"], outputs["speakers"])
    executive = build_executive_summary(meetings, call_summary, theme_summary, insights)
    final = {**outputs, "call_type_sentiment_summary": call_summary, "theme_summary": theme_summary, "theme_examples": theme_examples}
    for name, df in final.items():
        df.to_csv(output_dir / f"{name}.csv", index=False)
    write_json(output_dir / "stakeholder_insights.json", insights)
    write_json(output_dir / "executive_summary.json", executive)
    with pd.ExcelWriter(output_dir / "transcript_intelligence_report.xlsx", engine="openpyxl") as writer:
        for sheet, df in final.items():
            df.to_excel(writer, sheet_name=sheet[:31], index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Transcript Intelligence pipeline")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to dataset folder")
    parser.add_argument("--out", required=True, type=Path, help="Output folder")
    args = parser.parse_args()
    outputs = build_pipeline_outputs(args.dataset)
    write_outputs(outputs, args.out)
    meetings = outputs["meetings"]
    print("\nTranscript Intelligence Pipeline Completed")
    print("=" * 55)
    print(f"Processed meetings: {len(meetings)}")
    print(f"Output folder: {args.out}")
    if not meetings.empty:
        print("\nCall Type Distribution")
        print(meetings["call_type"].value_counts().to_string())
        print("\nTheme Distribution")
        print(meetings["primary_theme"].value_counts().to_string())
        print("\nRisk Distribution")
        print(meetings["risk_level"].value_counts().to_string())


if __name__ == "__main__":
    main()
