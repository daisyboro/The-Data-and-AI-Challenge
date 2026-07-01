"""
Inference pipeline: score all 100,000 candidates using the trained hybrid model.
Produces outputs/submission.csv with columns: candidate_id, predicted_score.

Usage:
    python 04_inference_pipeline.py
"""
import json
import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_FOLDER = r"D:\Hackathon\India_runs_data_and_ai_challenge"
CANDIDATE_FILE = os.path.join(PROJECT_FOLDER, "candidates.jsonl")
MODEL_PATH     = os.path.join(PROJECT_FOLDER, "outputs", "hybrid_lightgbm.pkl")
OUTPUT_FILE    = os.path.join(PROJECT_FOLDER, "outputs", "submission.csv")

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

    # Profile
    features = {
        "years_experience": profile.get("years_of_experience", 0),
        "relevant_title":   int(any(t in title for t in RELEVANT_TITLES)),
        "ai_industry":      int(any(x in industry for x in [
            "artificial intelligence", "machine learning", "software", "technology", "data"
        ])),
    }

    # Skills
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

    # Education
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

    # Career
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

    # Redrob signals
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


# ── Load Model ─────────────────────────────────────────────────────────────────
print("Loading hybrid model...")
hybrid_model = joblib.load(MODEL_PATH)
print("Hybrid model loaded!")

print("Loading Sentence Transformer...")
emb_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")

# ── Load All Candidates ────────────────────────────────────────────────────────
candidates = []
with open(CANDIDATE_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Loading candidates"):
        candidates.append(json.loads(line))
print(f"Loaded {len(candidates):,} candidates")

# ── Extract Features ───────────────────────────────────────────────────────────
print("Extracting structured features...")
rows = []
for candidate in tqdm(candidates, desc="Extracting features"):
    features = extract_features(candidate)
    features["candidate_id"] = candidate["candidate_id"]
    rows.append(features)

feature_df = pd.DataFrame(rows)
print(f"Feature matrix: {feature_df.shape}")

# ── Generate Embeddings ────────────────────────────────────────────────────────
print("Creating resume texts...")
resume_texts = [resume_to_text(c) for c in tqdm(candidates, desc="Building texts")]

print("Generating embeddings...")
embeddings = emb_model.encode(
    resume_texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)
print(f"Embedding shape: {embeddings.shape}")

# ── Combine & Predict ──────────────────────────────────────────────────────────
structured_X = feature_df.drop(columns=["candidate_id"]).values
X_hybrid     = np.hstack([structured_X, embeddings])
print(f"Hybrid feature matrix: {X_hybrid.shape}")

print("Predicting candidate scores...")
predictions = hybrid_model.predict(X_hybrid)
print(f"Predictions: {predictions.shape}")

# ── Build Reasoning Strings ────────────────────────────────────────────────────
candidate_lookup = {c["candidate_id"]: c for c in candidates}

def make_reasoning(cid):
    c       = candidate_lookup[cid]
    profile = c.get("profile", {})
    title   = profile.get("current_title", "Unknown")
    years   = profile.get("years_of_experience", 0)
    ai_count = sum(
        1 for skill in c.get("skills", [])
        if skill.get("name", "").lower() in AI_SKILLS
    )
    sig           = c.get("redrob_signals", {})
    response_rate = sig.get("recruiter_response_rate", 0)
    return f"{title} with {years} yrs; {ai_count} AI core skills; response rate {response_rate:.2f}."

# ── Save Submission ────────────────────────────────────────────────────────────
results = (
    pd.DataFrame({"candidate_id": feature_df["candidate_id"], "score": predictions})
    .sort_values("score", ascending=False)
    .reset_index(drop=True)
)

results.insert(1, "rank", range(1, len(results) + 1))
results["score"]     = results["score"].round(4)
results["reasoning"] = results["candidate_id"].map(make_reasoning)
results = results[["candidate_id", "rank", "score", "reasoning"]]

results.to_csv(OUTPUT_FILE, index=False)
print(f"\nSubmission saved to: {OUTPUT_FILE}")

print("\nScore distribution:")
print(results["score"].describe().round(4))

print("\nTop 10 candidates:")
print(results.head(10).to_string(index=False))
