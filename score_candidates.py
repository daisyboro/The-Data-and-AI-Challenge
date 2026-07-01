"""
Score all candidates against the Senior AI Engineer JD using Ollama.
Produces candidate_score.jsonl: {candidate_id, score, reasoning}.

Resumable — skips already-processed candidates on restart.

Usage:
    python score_candidates.py                         # default: qwen2.5:32b, 1 worker
    python score_candidates.py --model qwen2.5:32b --workers 4
    python score_candidates.py --model qwen2.5:7b-instruct-q4_K_M --workers 6

Time estimates (RTX 5090):
    qwen2.5:32b  1 worker  ~ 218 hrs  |  4 workers ~ 55 hrs
    qwen2.5:7b   1 worker  ~ 145 hrs  |  4 workers ~ 36 hrs
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from threading import Lock

from ollama import Client
from tqdm import tqdm

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",   default="qwen2.5:32b")
parser.add_argument("--workers", type=int, default=1, help="Parallel Ollama workers")
parser.add_argument("--sample",  type=int, default=None, help="Randomly sample N candidates from input")
parser.add_argument("--seed",    type=int, default=42,   help="Random seed for sampling")
parser.add_argument("--input",   default=None)
parser.add_argument("--output",  default=None)
args = parser.parse_args()

_BASE = "/home/gpu/Prasad_TBT/minute_data/India_runs_data_and_ai_challenge"
INPUT_FILE  = args.input  or os.path.join(_BASE, "candidates.jsonl")
OUTPUT_FILE = args.output or os.path.join(_BASE, "candidate_score.jsonl")
TODAY       = datetime.today().strftime("%Y-%m-%d")
MAX_RETRIES = 2

client     = Client(host="http://localhost:11434")
write_lock = Lock()

# ── System Prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a talent intelligence system scoring candidates for a specific engineering role.

JOB: Senior AI Engineer — Founding Team at Redrob AI (Series A). Pune/Noida, India. Hybrid.
EXPERIENCE: 5–9 years (flexible for strong evidence).

MUST-HAVE (core requirements):
1. Production experience with embeddings-based retrieval — sentence-transformers, BGE, E5, OpenAI embeddings, or similar.
2. Production experience with vector databases / hybrid search — Pinecone, Weaviate, Qdrant, Milvus, FAISS, Elasticsearch, OpenSearch.
3. Strong Python; actively writes production code (not just architect/manager).
4. Hands-on evaluation framework design for ranking systems — NDCG, MRR, MAP, A/B testing, offline-to-online correlation.
5. Experience at product companies (not purely IT-services/consulting shops).

POSITIVE SIGNALS (boost score):
- LLM fine-tuning experience (LoRA, QLoRA, PEFT)
- Learning-to-rank, hybrid retrieval, reranking systems
- Shipped end-to-end ranking/search/recommendation to real users
- India-based or willing to relocate to Pune/Noida
- Notice period ≤ 30 days ideal; ≤ 60 days acceptable
- Active on platform recently, good recruiter response rate
- Strong GitHub activity score

DISQUALIFIERS (penalise heavily — push score below 0.4):
- Entire career only at large IT-services firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, HCL) with zero product-company experience.
- Pure academia/research with no production deployment.
- AI exposure limited to < 12 months of LLM-API wrappers with no pre-LLM ML production work.
- Non-technical role (Marketing, HR, Sales, Finance, Operations) regardless of AI keywords in skills.
- Primary domain is computer vision, speech, or robotics with no NLP/IR/retrieval background.
- Has not written production code in 18+ months (pure architect or manager).

PLATFORM SIGNAL ADJUSTMENTS (apply after base score):
- recruiter_response_rate < 0.15  → –0.05 to –0.10 (hard to reach)
- last_active > 90 days ago       → –0.05 to –0.10 (may not be looking)
- notice_period > 90 days         → –0.05 (availability concern)
- interview_completion_rate < 0.5 → –0.03 (reliability signal)

SCORING SCALE:
  0.9 – 1.0 : Exceptional — production embeddings + vector search + ranking, product company, available
  0.7 – 0.9 : Strong — most core requirements met, minor gaps
  0.5 – 0.7 : Moderate — adjacent experience, 1-2 core gaps
  0.3 – 0.5 : Weak — some overlap but significant gaps
  0.0 – 0.3 : Poor — wrong domain, disqualified, or non-technical

IMPORTANT — do NOT let keyword matches fool you:
- A Marketing Manager listing "AI" skills is NOT a match.
- A Backend Engineer with only Kafka/Spark but zero retrieval/ranking experience is a partial match at best.
- A candidate with consulting-only background should not exceed 0.5 unless they have clear product-company stints.

Output ONLY a single valid JSON object — no markdown, no preamble, no trailing text:
{"score": <float 0.00–1.00 rounded to 2 decimal places>, "reasoning": "<2–3 sentences citing specific signals from the profile>"}
"""

# ── Candidate Serializer ───────────────────────────────────────────────────────
def serialize_candidate(c: dict) -> str:
    p   = c["profile"]
    sig = c["redrob_signals"]

    # Career — top 4 roles, short description
    career_lines = []
    for job in c.get("career_history", [])[:4]:
        desc = job["description"][:120].replace("\n", " ")
        career_lines.append(
            f"  · {job['title']} @ {job['company']} "
            f"[{job['industry']}, {job['company_size']}, {job['duration_months']}mo]: {desc}…"
        )

    # Top 10 skills by endorsements
    skills_sorted = sorted(c.get("skills", []), key=lambda s: s.get("endorsements", 0), reverse=True)[:10]
    skill_str = ", ".join(
        f"{s['name']}({s['proficiency'][0].upper()},{s.get('endorsements', 0)}e,{s.get('duration_months', 0)}mo)"
        for s in skills_sorted
    )

    # Skill assessment scores (if any)
    assessments = sig.get("skill_assessment_scores", {})
    assess_str  = ", ".join(f"{k}:{v:.0f}" for k, v in assessments.items()) if assessments else "–"

    # Education
    edu_str = "; ".join(
        f"{e['degree']} {e['field_of_study']} @ {e['institution']} ({e.get('tier', '?')})"
        for e in c.get("education", [])[:2]
    )

    # Certifications
    certs    = c.get("certifications", [])
    cert_str = ", ".join(f"{cert['name']}({cert['issuer']},{cert['year']})" for cert in certs[:3]) if certs else "–"

    # Days since last active
    try:
        days_inactive = (
            datetime.strptime(TODAY, "%Y-%m-%d") -
            datetime.strptime(sig["last_active_date"], "%Y-%m-%d")
        ).days
    except Exception:
        days_inactive = "?"

    lines = [
        f"CANDIDATE: {c['candidate_id']}",
        f"Title: {p['current_title']} | {p['years_of_experience']}yrs experience",
        f"Company: {p['current_company']} ({p['current_industry']}, {p['current_company_size']})",
        f"Location: {p['location']}, {p['country']} | Relocate: {sig['willing_to_relocate']}",
        f"Summary: {p['summary'][:280]}",
        "Career:",
        *career_lines,
        f"Top Skills: {skill_str}",
        f"Skill Assessments: {assess_str}",
        f"Education: {edu_str}",
        f"Certifications: {cert_str}",
        (
            f"Platform Signals: last_active={sig['last_active_date']}({days_inactive}d ago), "
            f"open_to_work={sig['open_to_work_flag']}, "
            f"recruiter_resp_rate={sig['recruiter_response_rate']:.2f}, "
            f"notice={sig['notice_period_days']}d, "
            f"github={sig['github_activity_score']}, "
            f"interview_completion={sig['interview_completion_rate']:.2f}, "
            f"work_mode={sig['preferred_work_mode']}"
        ),
    ]
    return "\n".join(lines)


# ── JSON Parser ────────────────────────────────────────────────────────────────
def _parse_json(raw: str) -> dict | None:
    raw = raw.strip()
    # Strip markdown code fences
    if "```" in raw:
        for part in raw.split("```"):
            part = part.removeprefix("json").strip()
            if part.startswith("{"):
                raw = part
                break
    # Extract first {...} block
    start = raw.find("{")
    end   = raw.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            pass
    return None


# ── Core Scorer ────────────────────────────────────────────────────────────────
def score_candidate(c: dict) -> dict:
    cid    = c["candidate_id"]
    prompt = serialize_candidate(c)

    last_raw = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp     = client.generate(
                model=args.model,
                system=SYSTEM_PROMPT,
                prompt=prompt,
                options={"temperature": 0, "seed": 42, "num_predict": 256, "num_ctx": 4096},
            )
            last_raw = resp["response"]
            result   = _parse_json(last_raw)

            if result and isinstance(result.get("score"), (int, float)) and "reasoning" in result:
                score = round(max(0.0, min(1.0, float(result["score"]))), 4)
                return {"candidate_id": cid, "score": score, "reasoning": str(result["reasoning"])}

            # Not valid JSON — retry with correction hint
            tqdm.write(f"  [{cid}] attempt {attempt}: JSON parse failed, retrying…")

        except Exception as e:
            last_raw = str(e)
            tqdm.write(f"  [{cid}] attempt {attempt}: error — {e}")

    return {
        "candidate_id": cid,
        "score":        None,
        "reasoning":    f"Failed after {MAX_RETRIES} attempts: {last_raw[:120]}",
        "error":        True,
    }


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    # Checkpoint: load already-processed IDs
    done: set[str] = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["candidate_id"])
                except Exception:
                    pass
    print(f"Already scored: {len(done)} candidates. Resuming…")

    # Load remaining candidates
    remaining: list[dict] = []
    with open(INPUT_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)
                if c["candidate_id"] not in done:
                    remaining.append(c)
            except Exception:
                pass

    # Random sample if requested
    if args.sample and args.sample < len(remaining):
        import random
        random.seed(args.seed)
        pool_size = len(remaining)
        remaining = random.sample(remaining, args.sample)
        print(f"Sampled {args.sample} candidates (seed={args.seed}) from {pool_size} remaining.")

    total = len(remaining)
    print(f"Remaining: {total} candidates  |  model: {args.model}  |  workers: {args.workers}")
    print(f"Output: {OUTPUT_FILE}\n")

    outfile = open(OUTPUT_FILE, "a", buffering=1)  # line-buffered

    errors = 0

    def process_and_write(c: dict) -> dict:
        result = score_candidate(c)
        with write_lock:
            outfile.write(json.dumps(result) + "\n")
        return result

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_and_write, c): c["candidate_id"] for c in remaining}
            with tqdm(total=total, desc="Scoring", unit="cand") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    if result.get("error"):
                        errors += 1
                    pbar.update(1)
                    pbar.set_postfix(errors=errors)
    else:
        with tqdm(total=total, desc="Scoring", unit="cand") as pbar:
            for c in remaining:
                result = process_and_write(c)
                if result.get("error"):
                    errors += 1
                pbar.update(1)
                pbar.set_postfix(errors=errors)

    outfile.close()
    succeeded = total - errors
    print(f"\nDone. {succeeded}/{total} succeeded, {errors} errors.")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
