import json
import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
CANDIDATE_FILE = r"D:\Hackathon\India_runs_data_and_ai_challenge\candidates.jsonl"
LABEL_FILE     = r"C:\Users\daisy\Downloads\candidate_score.jsonl"
MODEL_PATH     = r"D:\Hackathon\India_runs_data_and_ai_challenge\outputs\structured_lightgbm.pkl"
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
AI_SKILLS = {
    "python", "machine learning", "deep learning", "tensorflow", "pytorch",
    "langchain", "llm", "fine-tuning llms", "rag", "retrieval augmented generation",
    "hugging face", "transformers", "embeddings", "vector database", "vector db",
    "faiss", "pinecone", "weaviate", "milvus", "chromadb", "nlp", "bert", "gpt",
    "lora", "sentence transformers", "speech recognition", "image classification",
}

RELEVANT_TITLES = {
    "ai engineer", "machine learning engineer", "ml engineer", "data scientist",
    "nlp engineer", "research engineer", "applied scientist",
    "computer vision engineer", "deep learning engineer",
}

# ── Feature Extractors ─────────────────────────────────────────────────────────
def profile_features(candidate):
    profile  = candidate.get("profile", {})
    title    = profile.get("current_title", "").lower()
    industry = profile.get("current_industry", "").lower()
    return {
        "years_experience": profile.get("years_of_experience", 0),
        "relevant_title":   int(any(t in title for t in RELEVANT_TITLES)),
        "ai_industry":      int(any(x in industry for x in [
            "artificial intelligence", "machine learning", "software", "technology", "data"
        ])),
    }


def skill_features(candidate):
    skills = candidate.get("skills", [])
    ai_count, endorsements, duration = 0, 0, 0
    advanced = intermediate = beginner = 0
    for skill in skills:
        name = skill.get("name", "").lower()
        prof = skill.get("proficiency", "").lower()
        if prof == "advanced":    advanced += 1
        elif prof == "intermediate": intermediate += 1
        elif prof == "beginner":  beginner += 1
        if name in AI_SKILLS:
            ai_count    += 1
            endorsements += skill.get("endorsements", 0)
            duration     += skill.get("duration_months", 0)
    return {
        "total_skills":       len(skills),
        "ai_skill_count":     ai_count,
        "skill_endorsements": endorsements,
        "skill_duration":     duration,
        "advanced_skills":    advanced,
        "intermediate_skills": intermediate,
        "beginner_skills":    beginner,
    }


def education_features(candidate):
    education = candidate.get("education", [])
    if not education:
        return {"num_degrees": 0, "cs_degree": 0, "tier1_college": 0, "masters_or_phd": 0, "avg_cgpa": 0}
    cs_degree = tier1 = masters = 0
    cgpas = []
    for edu in education:
        field  = str(edu.get("field_of_study", "")).lower()
        degree = str(edu.get("degree", "")).lower()
        tier   = str(edu.get("tier", "")).lower()
        if any(x in field for x in ["computer", "artificial intelligence", "machine learning",
                                     "data", "software", "information technology"]):
            cs_degree = 1
        if tier == "tier_1":
            tier1 = 1
        if any(x in degree for x in ["master", "m.tech", "m.e", "m.s", "phd", "doctor"]):
            masters = 1
        nums = re.findall(r"\d+\.\d+|\d+", str(edu.get("grade", "")))
        if nums:
            cgpas.append(float(nums[0]))
    return {
        "num_degrees":   len(education),
        "cs_degree":     cs_degree,
        "tier1_college": tier1,
        "masters_or_phd": masters,
        "avg_cgpa":      np.mean(cgpas) if cgpas else 0,
    }


def career_features(candidate):
    history = candidate.get("career_history", [])
    current_job = large_company = startup_exp = enterprise_exp = ai_related = 0
    total_duration = 0
    industries = set()
    AI_KEYWORDS = [
        "machine learning", "deep learning", "llm", "rag", "retrieval",
        "embedding", "vector", "nlp", "computer vision", "artificial intelligence", "recommendation",
    ]
    for job in history:
        if job.get("is_current", False):
            current_job = 1
        total_duration += job.get("duration_months", 0)
        size = str(job.get("company_size", "")).lower()
        if "10001" in size or "5001" in size:
            enterprise_exp = large_company = 1
        elif "1-10" in size or "11-50" in size:
            startup_exp = 1
        ind = str(job.get("industry", "")).lower()
        if ind:
            industries.add(ind)
        if any(k in str(job.get("description", "")).lower() for k in AI_KEYWORDS):
            ai_related += 1
    n = len(history)
    return {
        "num_jobs":          n,
        "career_duration":   total_duration,
        "avg_job_duration":  total_duration / n if n else 0,
        "industry_diversity": len(industries),
        "currently_employed": current_job,
        "large_company_exp": large_company,
        "startup_exp":       startup_exp,
        "enterprise_exp":    enterprise_exp,
        "ai_related_jobs":   ai_related,
    }


def signal_features(candidate):
    sig         = candidate.get("redrob_signals", {})
    assessments = sig.get("skill_assessment_scores", {})
    avg_skill   = np.mean(list(assessments.values())) if assessments else 0
    max_skill   = max(assessments.values()) if assessments else 0
    salary      = sig.get("expected_salary_range_inr_lpa", {})
    return {
        "profile_complete":    sig.get("profile_completeness_score", 0),
        "profile_views":       sig.get("profile_views_received_30d", 0),
        "search_appearance":   sig.get("search_appearance_30d", 0),
        "saved_by_recruiters": sig.get("saved_by_recruiters_30d", 0),
        "applications":        sig.get("applications_submitted_30d", 0),
        "connections":         sig.get("connection_count", 0),
        "endorsements_received": sig.get("endorsements_received", 0),
        "response_rate":       sig.get("recruiter_response_rate", 0),
        "avg_response_time":   sig.get("avg_response_time_hours", 0),
        "github_activity":     sig.get("github_activity_score", 0),
        "avg_skill_score":     avg_skill,
        "max_skill_score":     max_skill,
        "num_assessments":     len(assessments),
        "notice_period":       sig.get("notice_period_days", 0),
        "salary_min":          salary.get("min", 0),
        "salary_max":          salary.get("max", 0),
        "open_to_work":        int(sig.get("open_to_work_flag", False)),
        "willing_to_relocate": int(sig.get("willing_to_relocate", False)),
        "interview_completion": sig.get("interview_completion_rate", 0),
        "offer_acceptance":    sig.get("offer_acceptance_rate", 0),
        "verified_email":      int(sig.get("verified_email", False)),
        "verified_phone":      int(sig.get("verified_phone", False)),
        "linkedin_connected":  int(sig.get("linkedin_connected", False)),
    }


def extract_features(candidate):
    features = {}
    features.update(profile_features(candidate))
    features.update(skill_features(candidate))
    features.update(education_features(candidate))
    features.update(career_features(candidate))
    features.update(signal_features(candidate))
    features["num_certifications"] = len(candidate.get("certifications", []))
    features["num_languages"]      = len(candidate.get("languages", []))
    return features


# ── Load Data ──────────────────────────────────────────────────────────────────
labels = pd.read_json(LABEL_FILE, lines=True)
labels = labels[labels["score"].notna()].copy()
print(f"Labels: {labels.shape}")

candidates = []
with open(CANDIDATE_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Loading candidates"):
        candidates.append(json.loads(line))
print(f"Candidates: {len(candidates)}")

# ── Build Feature Matrix ───────────────────────────────────────────────────────
candidate_lookup = {c["candidate_id"]: c for c in candidates}
rows = []
for _, row in tqdm(labels.iterrows(), total=len(labels), desc="Extracting features"):
    candidate = candidate_lookup.get(row["candidate_id"])
    if candidate is None:
        continue
    features = extract_features(candidate)
    features["candidate_id"] = row["candidate_id"]
    features["score"]        = row["score"]
    rows.append(features)

feature_df = pd.DataFrame(rows)
print(f"Feature matrix: {feature_df.shape}")

X = feature_df.drop(columns=["candidate_id", "score"])
y = feature_df["score"]

# ── Train / Evaluate ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

structured_model = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42)
print("Training structured model...")
structured_model.fit(X_train, y_train)

y_pred = structured_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("=" * 50)
print("Structured Model Results")
print("=" * 50)
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")

# Top feature importances
importance = (
    pd.DataFrame({"Feature": X.columns, "Importance": structured_model.feature_importances_})
    .sort_values("Importance", ascending=False)
)
print("\nTop 10 Feature Importances:")
print(importance.head(10).to_string(index=False))

# ── Save Model ─────────────────────────────────────────────────────────────────
joblib.dump(structured_model, MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")
