# Transcript Intelligence — Final Assessment Submission

This submission completes the take-home assignment except for the video recording, which must be recorded manually.

## What is included

- `src/pipeline.py` — production-style Python pipeline
- `output/` — generated CSV, JSON, and Excel reports from the 100-meeting dataset
- `Transcript_Intelligence_Final_Leadership_Deck.pptx` — leadership presentation with real insights and charts
- `notebooks/transcript_intelligence_analysis.ipynb` — reference notebook for review/demo
- `docs/video_demo_script.md` — 5–10 minute video narration script
- `requirements.txt` — dependencies

## How to run

```bash
python src/pipeline.py --dataset dataset --out output
```

If running from the source folder:

```bash
python pipeline.py --dataset ../dataset --out ../output
```

## Pipeline outputs

- `meetings.csv` — one normalized row per meeting
- `call_type_sentiment_summary.csv` — sentiment trends across support/external/internal calls
- `theme_summary.csv` — theme/category distribution and metrics
- `theme_examples.csv` — representative examples for each theme
- `speakers.csv` — speaker participation and sentiment metrics
- `actions.csv` — extracted action-item candidates
- `decisions.csv` — extracted decision candidates
- `entities.csv` — lightweight entity extraction output
- `topics.csv` — top keywords/topics per meeting
- `relationships.csv` — graph-style relationship records
- `executive_summary.json` — leadership-ready summary
- `stakeholder_insights.json` — bonus insight ideas
- `transcript_intelligence_report.xlsx` — combined Excel report

## Approach

The baseline is deterministic and explainable: keyword scoring, rule-based categorization, provided sentiment labels, and transparent aggregation. This is intentional because leadership and reviewers can inspect every classification decision. The deck also describes how this could mature into a GenAI/embedding-powered system for semantic clustering, LLM structured extraction, and RAG search.
