"""
Model analysis: evaluate the hybrid model with plots and SHAP explanations.

Usage:
    python 05_model_analysis.py
"""
import json
import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_FOLDER = r"D:\Hackathon\India_runs_data_and_ai_challenge"
CANDIDATE_FILE = os.path.join(PROJECT_FOLDER, "candidates.jsonl")
LABEL_FILE     = r"C:\Users\daisy\Downloads\candidate_score.jsonl"
MODEL_PATH     = os.path.join(PROJECT_FOLDER, "outputs", "hybrid_lightgbm.pkl")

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
def resume_to_text(candidate):
    profile = candidate.get("profile", {})
    parts = [
        "PROFILE",
        f"Headline: {profile.get('headline', '')}",
        f"Summary: {profile.get('summary', '')}",
        f"Current Title: {profile.get('current_title', '')}",
        f"Current Company: {profile.get('current_company', '')}",
        f"Industry: {profile.get('current_industry', '')}",
        "CAREER HISTORY",
    ]
    for job in candidate.get("career_history", []):
        parts.append(
            f"Title: {job.get('title', '')}. Company: {job.get('company', '')}. "
            f"Industry: {job.get('industry', '')}. Description: {job.get('description', '')}"
        )
    parts.append("SKILLS")
    for skill in candidate.get("skills", []):
        parts.append(f"Skill: {skill.get('name', '')}. Proficiency: {skill.get('proficiency', '')}")
    parts.append("EDUCATION")
    for edu in candidate.get("education", []):
        parts.append(
            f"Degree: {edu.get('degree', '')}. Field: {edu.get('field_of_study', '')}. "
            f"Institution: {edu.get('institution', '')}"
        )
    parts.append("CERTIFICATIONS")
    for cert in candidate.get("certifications", []):
        name = cert.get("name", "") if isinstance(cert, dict) else cert
        parts.append(f"Certification: {name}")
    parts.append("LANGUAGES")
    for lang in candidate.get("languages", []):
        name = lang.get("name", "") if isinstance(lang, dict) else lang
        parts.append(f"Language: {name}")
    return " ".join(str(x) for x in parts if x)


def extract_features(candidate):
    profile  = candidate.get("profile", {})
    title    = profile.get("current_title", "").lower()
    industry = profile.get("current_industry", "").lower()

    features = {
        "years_experience": profile.get("years_of_experience", 0),
        "relevant_title":   int(any(t in title for t in RELEVANT_TITLES)),
        "ai_industry":      int(any(x in industry for x in [
            "artificial intelligence", "machine learning", "software", "technology", "data"
        ])),
    }

    skills = candidate.get("skills", [])
    ai_count = endorsements = duration = advanced = intermediate = beginner = 0
    for skill in skills:
        name = skill.get("name", "").lower()
        prof = skill.get("proficiency", "").lower()
        if prof == "advanced":       advanced += 1
        elif prof == "intermediate": intermediate += 1
        elif prof == "beginner":     beginner += 1
        if name in AI_SKILLS:
            ai_count    += 1
            endorsements += skill.get("endorsements", 0)
            duration     += skill.get("duration_months", 0)
    features.update({
        "total_skills":        len(skills),
        "ai_skill_count":      ai_count,
        "skill_endorsements":  endorsements,
        "skill_duration":      duration,
        "advanced_skills":     advanced,
        "intermediate_skills": intermediate,
        "beginner_skills":     beginner,
    })

    education = candidate.get("education", [])
    if education:
        cs_degree = tier1 = masters = 0
        cgpas = []
        for edu in education:
            field  = str(edu.get("field_of_study", "")).lower()
            degree = str(edu.get("degree", "")).lower()
            t      = str(edu.get("tier", "")).lower()
            if any(x in field for x in ["computer", "artificial intelligence", "machine learning",
                                         "data", "software", "information technology"]):
                cs_degree = 1
            if t == "tier_1":
                tier1 = 1
            if any(x in degree for x in ["master", "m.tech", "m.e", "m.s", "phd", "doctor"]):
                masters = 1
            nums = re.findall(r"\d+\.\d+|\d+", str(edu.get("grade", "")))
            if nums:
                cgpas.append(float(nums[0]))
        features.update({
            "num_degrees":    len(education),
            "cs_degree":      cs_degree,
            "tier1_college":  tier1,
            "masters_or_phd": masters,
            "avg_cgpa":       np.mean(cgpas) if cgpas else 0,
        })
    else:
        features.update({"num_degrees": 0, "cs_degree": 0, "tier1_college": 0, "masters_or_phd": 0, "avg_cgpa": 0})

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
    features.update({
        "num_jobs":           n,
        "career_duration":    total_duration,
        "avg_job_duration":   total_duration / n if n else 0,
        "industry_diversity": len(industries),
        "currently_employed": current_job,
        "large_company_exp":  large_company,
        "startup_exp":        startup_exp,
        "enterprise_exp":     enterprise_exp,
        "ai_related_jobs":    ai_related,
    })

    sig         = candidate.get("redrob_signals", {})
    assessments = sig.get("skill_assessment_scores", {})
    avg_skill   = np.mean(list(assessments.values())) if assessments else 0
    max_skill   = max(assessments.values()) if assessments else 0
    salary      = sig.get("expected_salary_range_inr_lpa", {})
    features.update({
        "profile_complete":      sig.get("profile_completeness_score", 0),
        "profile_views":         sig.get("profile_views_received_30d", 0),
        "search_appearance":     sig.get("search_appearance_30d", 0),
        "saved_by_recruiters":   sig.get("saved_by_recruiters_30d", 0),
        "applications":          sig.get("applications_submitted_30d", 0),
        "connections":           sig.get("connection_count", 0),
        "endorsements_received": sig.get("endorsements_received", 0),
        "response_rate":         sig.get("recruiter_response_rate", 0),
        "avg_response_time":     sig.get("avg_response_time_hours", 0),
        "github_activity":       sig.get("github_activity_score", 0),
        "avg_skill_score":       avg_skill,
        "max_skill_score":       max_skill,
        "num_assessments":       len(assessments),
        "notice_period":         sig.get("notice_period_days", 0),
        "salary_min":            salary.get("min", 0),
        "salary_max":            salary.get("max", 0),
        "open_to_work":          int(sig.get("open_to_work_flag", False)),
        "willing_to_relocate":   int(sig.get("willing_to_relocate", False)),
        "interview_completion":  sig.get("interview_completion_rate", 0),
        "offer_acceptance":      sig.get("offer_acceptance_rate", 0),
        "verified_email":        int(sig.get("verified_email", False)),
        "verified_phone":        int(sig.get("verified_phone", False)),
        "linkedin_connected":    int(sig.get("linkedin_connected", False)),
    })
    features["num_certifications"] = len(candidate.get("certifications", []))
    features["num_languages"]      = len(candidate.get("languages", []))
    return features


# ── Load Model & Data ──────────────────────────────────────────────────────────
print("Loading model...")
hybrid_model = joblib.load(MODEL_PATH)

labels = pd.read_json(LABEL_FILE, lines=True)
labels = labels[labels["score"].notna()].reset_index(drop=True)

candidates = []
with open(CANDIDATE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        candidates.append(json.loads(line))
print(f"Candidates: {len(candidates)}")

candidate_lookup = {c["candidate_id"]: c for c in candidates}

# ── Build Features ─────────────────────────────────────────────────────────────
rows, resume_texts, scores = [], [], []
for _, row in tqdm(labels.iterrows(), total=len(labels), desc="Building features"):
    candidate = candidate_lookup.get(row["candidate_id"])
    if candidate is None:
        continue
    rows.append(extract_features(candidate))
    resume_texts.append(resume_to_text(candidate))
    scores.append(row["score"])

feature_df = pd.DataFrame(rows)
y          = np.array(scores)

print("Loading Sentence Transformer...")
emb_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = emb_model.encode(
    resume_texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

structured_X = feature_df.values
X = np.hstack([structured_X, embeddings])

_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Evaluate ───────────────────────────────────────────────────────────────────
predictions = hybrid_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae  = mean_absolute_error(y_test, predictions)
r2   = r2_score(y_test, predictions)
corr = np.corrcoef(y_test, predictions)[0, 1]

print("\n" + "=" * 50)
print("Hybrid Model — Test Set Metrics")
print("=" * 50)
print(f"RMSE             : {rmse:.4f}")
print(f"MAE              : {mae:.4f}")
print(f"R²               : {r2:.4f}")
print(f"Pearson r        : {corr:.4f}")
print(f"Structured feats : {structured_X.shape[1]}")
print(f"Embedding feats  : {embeddings.shape[1]}")
print(f"Total features   : {X.shape[1]}")

# ── Plot 1: Predicted vs Actual ────────────────────────────────────────────────
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.4, s=10)
plt.plot([0, 1], [0, 1], "r--", linewidth=2)
plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")
plt.title(f"Predicted vs Actual  (R²={r2:.3f}, r={corr:.3f})")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("predicted_vs_actual.png", dpi=150)
plt.show()

# ── Plot 2: Residuals ──────────────────────────────────────────────────────────
residuals = y_test - predictions
plt.figure(figsize=(8, 6))
plt.scatter(predictions, residuals, alpha=0.4, s=10)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Score")
plt.ylabel("Residual")
plt.title("Residual Plot")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("residuals.png", dpi=150)
plt.show()

# ── Plot 3: Score Distribution ─────────────────────────────────────────────────
plt.figure(figsize=(8, 5))
plt.hist(predictions, bins=40, edgecolor="black")
plt.xlabel("Predicted Score")
plt.ylabel("Count")
plt.title("Distribution of Predicted Scores (test set)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("score_distribution.png", dpi=150)
plt.show()

# ── Plot 4: Feature Importance ─────────────────────────────────────────────────
feature_names = list(feature_df.columns) + [f"emb_{i}" for i in range(embeddings.shape[1])]
importance_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": hybrid_model.feature_importances_})
    .sort_values("Importance", ascending=False)
)

print("\nTop 20 Feature Importances:")
print(importance_df.head(20).to_string(index=False))

top20 = importance_df.head(20)
plt.figure(figsize=(10, 8))
plt.barh(top20["Feature"][::-1], top20["Importance"][::-1])
plt.xlabel("Importance")
plt.title("Top 20 Feature Importances — Hybrid Model")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()

# ── SHAP Analysis ──────────────────────────────────────────────────────────────
try:
    import shap
    print("\nRunning SHAP analysis on 200 test samples...")
    explainer   = shap.TreeExplainer(hybrid_model)
    X_sample    = X_test[:200]
    shap_values = explainer.shap_values(X_sample)

    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=150)
    plt.show()

    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig("shap_bar.png", dpi=150)
    plt.show()
    print("SHAP plots saved.")
except ImportError:
    print("shap not installed — skipping SHAP analysis. Install with: pip install shap")

# ── Worst Predictions ─────────────────────────────────────────────────────────
analysis = pd.DataFrame({"Actual": y_test, "Predicted": predictions})
analysis["Absolute Error"] = (analysis["Actual"] - analysis["Predicted"]).abs()
print("\nTop 10 worst predictions:")
print(analysis.sort_values("Absolute Error", ascending=False).head(10).to_string(index=False))
