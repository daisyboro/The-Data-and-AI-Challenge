# India Runs — Data & AI Challenge
### Candidate Ranking for Senior AI Engineer Role

---

## Problem Statement

Given a pool of **100,000 candidates** on the Redrob platform, rank them by fit for a specific job opening:

> **Senior AI Engineer — Founding Team at Redrob AI (Series A)**
> Pune/Noida, India. Hybrid. 5–9 years experience.
> Core requirements: production embeddings-based retrieval, vector databases, strong Python, evaluation framework design, product-company background.

Each candidate is represented as a rich JSON profile containing career history, skills (with endorsements and duration), education, certifications, and Redrob platform signals (GitHub activity, recruiter response rate, salary expectations, interview completion, etc.).

The task is to produce a `submission.csv` with a predicted fit score (0–1) for every candidate.

---

## Approach

The solution is a **three-stage pipeline**: LLM-based label generation → feature engineering and embedding → hybrid LightGBM model.

```
candidates.jsonl (100k)
        │
        ▼
┌─────────────────────────┐
│  score_candidates.py    │  LLM scoring via Ollama (qwen2.5:32b)
│  10,000 candidates      │  → candidate_score.jsonl (labels)
└─────────────────────────┘
        │
        ├──────────────────────────────┐
        ▼                              ▼
┌──────────────────┐       ┌────────────────────┐
│  Structured      │       │  Semantic           │
│  Features (49)   │       │  Embeddings (384)   │
│  02_structured   │       │  all-MiniLM-L6-v2   │
│  _model.py       │       │  01_embedding       │
│  R²: 0.72        │       │  _model.py          │
└──────────────────┘       │  R²: 0.74           │
        │                  └────────────────────┘
        └─────────┬────────┘
                  ▼
        ┌──────────────────────┐
        │  Hybrid LightGBM     │
        │  433 features        │
        │  03_hybrid_model.py  │
        │  R²: 0.77            │
        │  Pearson r: 0.879    │
        └──────────────────────┘
                  │
                  ▼
        ┌──────────────────────┐
        │  Inference (100k)    │
        │  04_inference        │
        │  _pipeline.py        │
        └──────────────────────┘
                  │
                  ▼
           submission.csv
```

---

## Stage 1 — LLM Label Generation (`score_candidates.py`)

Since no human labels were provided, an LLM was used to score a **10,000-candidate sample** to create training data.

- **Model**: `qwen2.5:32b` via Ollama (local inference)
- **Approach**: Each candidate is serialized into a compact structured text block and sent to the LLM with a detailed system prompt encoding the full job specification
- **System prompt covers**: must-have skills, positive signals, disqualifiers (e.g. pure IT-services background, non-technical roles), platform signal adjustments (response rate, activity recency, notice period), and a 5-tier scoring rubric
- **Output**: `candidate_score.jsonl` — `{candidate_id, score, reasoning}` per candidate
- **Resumable**: checkpoints already-scored candidates so the job can be interrupted and restarted
- **Parallelism**: configurable `--workers` flag for multi-threaded Ollama calls

---

## Stage 2 — Feature Engineering (`02_structured_model.py`)

49 hand-crafted features across 6 groups:

| Group | Features |
|---|---|
| **Profile** | Years of experience, relevant AI title (binary), AI industry (binary) |
| **Skills** | Total skills, AI-specific skill count, total endorsements and duration for AI skills, advanced/intermediate/beginner counts |
| **Education** | Number of degrees, CS-related field (binary), tier-1 institution (binary), Masters/PhD (binary), average CGPA |
| **Career** | Number of jobs, total and average tenure, industry diversity, enterprise/startup experience flags, AI-related job count (by description keywords) |
| **Redrob Signals** | Profile completeness, views, search appearances, recruiter saves, applications, connections, endorsements received, recruiter response rate, GitHub activity score, skill assessment scores (avg/max/count), salary range, notice period, interview completion rate, offer acceptance rate, contact verification flags, LinkedIn connection |
| **Other** | Number of certifications, number of languages |

Top correlated features with target score: `num_assessments` (r=0.52), `salary_max` (0.51), `skill_endorsements` (0.51), `search_appearance` (0.47), `max_skill_score` (0.46).

---

## Stage 3 — Semantic Embeddings (`01_embedding_model.py`)

Each candidate's profile is serialized into a structured plain-text document (sections: PROFILE, CAREER HISTORY, SKILLS, EDUCATION, CERTIFICATIONS, LANGUAGES) and encoded using **`all-MiniLM-L6-v2`** (384-dimensional vectors, L2-normalized).

This captures semantic signals that rule-based features miss — e.g. a candidate describing building production RAG pipelines in free text will cluster near other strong candidates without needing explicit keyword rules.

---

## Stage 4 — Hybrid Model (`03_hybrid_model.py`)

Structured features (49-dim) and embeddings (384-dim) are **horizontally concatenated** into a single 433-dim vector per candidate. A **LightGBM regressor** is trained on this combined representation.

LightGBM was chosen because it handles mixed-scale tabular + dense embedding features efficiently, doesn't require feature scaling, and handles the skewed score distribution naturally.

**Hyperparameters**: `n_estimators=500`, `learning_rate=0.05`, `num_leaves=31`, `random_state=42`

### Model Comparison

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Embedding-only (01) | 0.0525 | 0.0376 | 0.741 |
| Structured-only (02) | 0.0541 | 0.0382 | 0.722 |
| **Hybrid (03)** | **0.0490** | **0.0354** | **0.772** |

The hybrid model achieves a **Pearson r = 0.879** on the held-out test set.

Top features by SHAP importance: `response_rate`, `interview_completion`, `salary_max`, `years_experience`, `profile_views`, `endorsements_received`, `avg_job_duration` — plus several embedding dimensions.

---

## Stage 5 — Inference (`04_inference_pipeline.py`)

The trained hybrid model is run on all 100,000 candidates to produce the final submission. Candidates are ranked by predicted score in descending order.

Score distribution across 100k candidates:
- Mean: ~0.18 | Median: ~0.13 | 75th percentile: ~0.24 | Max: ~0.88

Most candidates score below 0.25 (non-AI backgrounds), with a long tail of strong AI engineers scoring 0.5–0.9.

---

## Files

```
CompetionOutputs/
├── score_candidates.py          # Stage 0: LLM scoring to generate training labels
├── 01_embedding_model.py        # Stage 1: Sentence embedding + LightGBM
├── 02_structured_model.py       # Stage 2: Hand-crafted features + LightGBM
├── 03_hybrid_model.py           # Stage 3: Hybrid model (best)
├── 04_inference_pipeline.py     # Stage 4: Score all 100k candidates
├── 05_model_analysis.py         # Evaluation: metrics, plots, SHAP
└── outputs/
    ├── embedding_lightgbm.pkl   # Saved embedding model
    ├── structured_lightgbm.pkl  # Saved structured model
    ├── hybrid_lightgbm.pkl      # Saved hybrid model (used for inference)
    └── submission.csv           # Final submission
```

---

## Setup & Usage

### Requirements

```bash
pip install sentence-transformers lightgbm scikit-learn pandas numpy tqdm joblib
pip install shap            # optional, for model analysis
pip install ollama          # only needed for score_candidates.py
```

### Run Order

```bash
# 1. Generate training labels (requires Ollama + qwen2.5:32b — slow, resumable)
python score_candidates.py --model qwen2.5:32b --workers 4

# 2. Train individual models
python 01_embedding_model.py
python 02_structured_model.py

# 3. Train the hybrid model (best)
python 03_hybrid_model.py

# 4. Score all 100k candidates
python 04_inference_pipeline.py

# 5. Analyze results
python 05_model_analysis.py
```

### Path Configuration

Update the `PROJECT_FOLDER` and `LABEL_FILE` variables at the top of each script to point to your local data directory.

---

## Key Design Decisions

**Why LLM labels?** No ground-truth human scores were provided. The LLM (qwen2.5:32b) was prompted with the full job specification to act as an expert screener. This is faster than human annotation at scale and produces consistent, reasoning-backed scores.

**Why hybrid over either alone?** Structured features capture domain logic (is this an AI skill? tier-1 college? large company?) while embeddings capture semantic meaning from free-text descriptions. Both signals are complementary; combining them gives a consistent ~5% R² improvement.

**Why LightGBM?** The 433-dimensional feature space is mixed-scale (binary flags, counts, continuous signals, embeddings). LightGBM handles this without preprocessing, trains quickly, and is interpretable via SHAP.

**Why `all-MiniLM-L6-v2`?** Fast inference (384-dim), strong semantic quality for English professional text, and widely available via `sentence-transformers`. A larger model (e.g. `bge-large`) could improve accuracy at higher compute cost.
