import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_FOLDER = r"D:\Hackathon\India_runs_data_and_ai_challenge"
CANDIDATE_FILE = os.path.join(PROJECT_FOLDER, "candidates.jsonl")
LABEL_FILE     = r"C:\Users\daisy\Downloads\candidate_score.jsonl"
EMBEDDING_FILE = os.path.join(PROJECT_FOLDER, "resume_embeddings.npy")
OUTPUT_DIR     = os.path.join(PROJECT_FOLDER, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load Labels ────────────────────────────────────────────────────────────────
labels = []
with open(LABEL_FILE, "r", encoding="utf-8") as f:
    for line in f:
        labels.append(json.loads(line))
labels = pd.DataFrame(labels)
print(f"Labels loaded: {labels.shape}")

# ── Load Candidates ────────────────────────────────────────────────────────────
candidates = []
with open(CANDIDATE_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Loading candidates"):
        candidates.append(json.loads(line))
print(f"Candidates loaded: {len(candidates)}")

labeled_ids = set(labels["candidate_id"])
labeled_candidates = [c for c in candidates if c["candidate_id"] in labeled_ids]
print(f"Matched labeled candidates: {len(labeled_candidates)}")

# ── Resume → Text ──────────────────────────────────────────────────────────────
def resume_to_text(candidate):
    profile = candidate.get("profile", {})
    parts = []

    parts.append("PROFILE")
    parts.append(f"Headline: {profile.get('headline', '')}")
    parts.append(f"Summary: {profile.get('summary', '')}")
    parts.append(f"Current Title: {profile.get('current_title', '')}")
    parts.append(f"Current Company: {profile.get('current_company', '')}")
    parts.append(f"Industry: {profile.get('current_industry', '')}")

    parts.append("CAREER HISTORY")
    for job in candidate.get("career_history", []):
        parts.append(
            f"Title: {job.get('title', '')}. "
            f"Company: {job.get('company', '')}. "
            f"Industry: {job.get('industry', '')}. "
            f"Description: {job.get('description', '')}"
        )

    parts.append("SKILLS")
    for skill in candidate.get("skills", []):
        parts.append(f"Skill: {skill.get('name', '')}. Proficiency: {skill.get('proficiency', '')}")

    parts.append("EDUCATION")
    for edu in candidate.get("education", []):
        parts.append(
            f"Degree: {edu.get('degree', '')}. "
            f"Field: {edu.get('field_of_study', '')}. "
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


# ── Generate Embeddings ────────────────────────────────────────────────────────
print("Creating resume texts...")
resume_texts = [resume_to_text(c) for c in tqdm(labeled_candidates)]

print("Loading SentenceTransformer model...")
sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = sentence_model.encode(
    resume_texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)
print(f"Embedding shape: {embeddings.shape}")

np.save(EMBEDDING_FILE, embeddings)
print(f"Embeddings saved to: {EMBEDDING_FILE}")

# ── Prepare Labels ─────────────────────────────────────────────────────────────
score_lookup = dict(zip(labels["candidate_id"], labels["score"]))
y = np.array([score_lookup[c["candidate_id"]] for c in labeled_candidates])

mask = ~pd.isna(y)
X, y = embeddings[mask], y[mask]
print(f"Feature matrix: {X.shape} | Target: {y.shape}")

# ── Train / Evaluate ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

embedding_model = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42)
print("Training embedding model...")
embedding_model.fit(X_train, y_train)

predictions = embedding_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae  = mean_absolute_error(y_test, predictions)
r2   = r2_score(y_test, predictions)

print("=" * 50)
print("Embedding Model Results")
print("=" * 50)
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")

# ── Save Model ─────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(OUTPUT_DIR, "embedding_lightgbm.pkl")
joblib.dump(embedding_model, MODEL_PATH)
print(f"Model saved to: {MODEL_PATH}")
