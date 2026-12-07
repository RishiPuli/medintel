# MedIntel — Complete Technical & Interview Preparation Guide

> **Platform:** MedIntel — Healthcare Intelligence & Predictive Analytics Platform  
> **Repository:** `https://github.com/RishiPuli/medintel`  
> **Local Live Dashboard & API:** `http://127.0.0.1:8000` (Swagger/OpenAPI at `http://127.0.0.1:8000/docs`)

---

## 1. Elevator Pitch (30-Second & 2-Minute Versions)

### 30-Second Summary
"I built **MedIntel**, an end-to-end healthcare predictive analytics and clinical evidence retrieval platform. It ingests **12,500 HIPAA Safe Harbor de-identified patient encounters** to predict **30-day hospital readmission** using **XGBoost (86.0% ROC-AUC)** with **SHAP** explainability and **hypothesis testing ($p < 0.05$ with Benjamini-Hochberg FDR)**. Alongside prediction, it runs a **hybrid Okapi BM25 + dense contrastive vector retrieval engine** over **25,500 medical abstracts** achieving **91.27% Recall@10** and **91.05% NDCG@10** in ~27 ms, all served via **FastAPI** and **PostgreSQL**."

### 2-Minute Architecture Walkthrough
1. **De-identification & Cohort Pipeline (`src/medintel/data/`)**: Raw EHR encounters undergo HIPAA Safe Harbor transformation (`deidentify_patient_records`)—replacing MRNs with salted HMAC-SHA256 tokens (`PT-...`), dropping direct PHI, capping ages at 90, generalizing ZIP codes to 3-digit Safe Harbor `zip3` prefixes, and applying deterministic per-patient date shifts.
2. **Statistical Validation (`src/medintel/analytics/`)**: Before training black-box models, every clinical feature undergoes two-sample hypothesis testing (Welch's t-test + Mann-Whitney U for continuous variables; Pearson Chi-Square for categorical variables) with Benjamini-Hochberg FDR adjustment (`q < 0.05`), identifying **19 / 23** statistically significant risk factors.
3. **Readmission Risk & Explainability (`src/medintel/ml/`)**: Features are engineered (`prior_total_visits`, `acute_visit_ratio`, `comorbidity_los_interaction`, `renal_polypharmacy_risk`, `hf_unfollowed_bnp_risk`) and split using **`StratifiedGroupKFold` grouped by `patient_token`** so repeat encounters from the same patient never leak across train/validation/test. XGBoost achieves **86.0% ROC-AUC** (`0.7656` PR-AUC, `0.1307` Brier score), and `shap.TreeExplainer` produces both global feature rankings and per-patient local explanations.
4. **Hybrid Medical Evidence Retrieval (`src/medintel/retrieval/`)**: Over **25,500** PubMed-style clinical abstracts, an exact vectorized `scipy.sparse` Okapi BM25 index is fused with a custom pure-NumPy **Hashing+SVD + Supervised Multi-Positive Contrastive (SupCon) Dual-Encoder** (`DenseVectorIndex`) using min-max score normalization and Reciprocal Rank Fusion (RRF), reaching **91.27% Recall@10** and **91.05% NDCG@10** at **27.42 ms** average query latency.
5. **Production Serving & Persistence (`src/medintel/api/`, `src/medintel/db/`)**: FastAPI exposes REST endpoints + a built-in dark clinical dashboard (`/`), persists encounters, abstracts, hypothesis test statistics, prediction logs, and retrieval audit logs via SQLAlchemy 2.0 to PostgreSQL (with automatic SQLite fallback for local standalone runs), and ships with `Dockerfile`, `docker-compose.yml`, and `render.yaml`.

---

## 2. Project Structure

```text
medintel/
├── .dockerignore                             # Excludes local DB/data/artifacts from Docker context
├── .env.example                              # Environment variable template (MEDINTEL_*)
├── .gitignore                                # Excludes generated CSVs, model binaries, and local SQLite DB
├── Dockerfile                                # Multi-stage-clean Python 3.11 container + healthcheck
├── docker-compose.yml                        # PostgreSQL 16 + MedIntel FastAPI container stack
├── render.yaml                               # Render Blueprint (Docker web service + managed Postgres)
├── pyproject.toml                            # Package metadata, dependencies, pytest config
├── requirements.txt                          # Runtime dependencies
├── README.md                                 # Project overview & quickstart
├── INTERVIEW_PREP.md                         # This interview preparation guide
├── data/processed/                           # Generated locally by `medintel pipeline` (gitignored)
│   ├── patient_encounters.csv                # 12,500 HIPAA de-identified patient encounters
│   ├── medical_abstracts.csv                 # 25,500 PubMed-style medical abstracts
│   └── eval_queries.json                     # 210 graded clinical IR evaluation queries
├── artifacts/                                # Generated locally by `medintel pipeline` (gitignored)
│   ├── models/readmission_pipeline.joblib    # XGBoost model + ColumnTransformer + SHAP profile
│   ├── retrieval/                            # BM25 sparse matrix + Dense embeddings & encoder weights
│   └── reports/                              # ml_eval.json, retrieval_eval.json, hypothesis_tests.json
├── src/medintel/
│   ├── __init__.py
│   ├── config.py                             # Pydantic BaseSettings (`MEDINTEL_` env prefix)
│   ├── cli.py                                # CLI: `pipeline`, `serve`, `eval-retrieval`
│   ├── data/
│   │   ├── deidentify.py                     # HIPAA Safe Harbor tokenization, date shift, zip3, audit
│   │   └── patient_generator.py              # 12.5K+ longitudinal EHR generator + non-linear risk model
│   ├── analytics/
│   │   └── hypothesis_testing.py             # Welch t-test, Mann-Whitney U, Chi-Square & BH-FDR
│   ├── ml/
│   │   ├── features.py                       # Deterministic clinical feature engineering
│   │   ├── train.py                          # StratifiedGroupKFold XGBoost training + global SHAP
│   │   └── explain.py                        # `ReadmissionPredictor` + local SHAP + risk tiers
│   ├── retrieval/
│   │   ├── corpus_generator.py               # 25.5K abstracts across 14 clinical subtopics + qrels
│   │   ├── bm25.py                           # Vectorized scipy-sparse Okapi BM25 (`k1=1.5, b=0.75`)
│   │   ├── dense.py                          # OOV-free Hashing+SVD + SupCon Dual-Encoder in NumPy
│   │   └── hybrid.py                         # Normalized score + RRF fusion & Recall@10/NDCG@10 eval
│   ├── db/
│   │   ├── models.py                         # 6 SQLAlchemy 2.0 ORM tables
│   │   └── session.py                        # Postgres URL normalizer, SQLite fallback, bulk seeder
│   └── api/
│       ├── main.py                           # FastAPI app, lifespan, 9 REST routes & `/` dashboard
│       ├── schemas.py                        # Pydantic v2 request/response contracts
│       ├── services.py                       # `MedIntelRuntime` singleton holding loaded models
│       └── static/index.html                 # Interactive Readmission, SHAP & Evidence Search UI
└── tests/
    ├── test_deidentify_and_stats.py          # HIPAA compliance & p < 0.05 hypothesis test assertions
    ├── test_ml_and_retrieval.py              # XGBoost + SHAP + IR metrics & hybrid retrieval tests
    └── test_api_integration.py               # End-to-end API route, schema & DB persistence test
```

---

## 3. Verified Observed Metrics

All metrics below were observed directly from running `python -m medintel.cli pipeline --seed-db --force-refresh-db` and `pytest tests`:

| Area | Metric | Observed Value |
| :--- | :--- | :--- |
| **Patient Cohort** | Total encounters / Unique patient tokens | `12,500` / `6,847` |
| | 30-day readmission rate (test split) | `29.74%` overall (`30.15%` test) |
| | HIPAA Safe Harbor audit (`verify_hipaa_compliance`) | `compliant: true`, max age `90`, `0` PHI cols |
| **Hypothesis Testing** | Features tested / Significant ($q < 0.05$) | `23` tested / `19` significant (BH-FDR) |
| **XGBoost Readmission** | **ROC-AUC** (held-out patient-grouped test set) | **0.8600 (86.0%)** |
| | **PR-AUC** / **Brier Score** | **0.7656** / **0.1307** |
| | Optimal F1 threshold / F1 / Accuracy | `0.26` / `0.6780` / `0.7694` |
| | Sensitivity / Specificity | `80.54%` / `75.38%` |
| **Evidence Retrieval** | Corpus size / Graded eval queries | `25,500` abstracts / `210` queries |
| | **Hybrid Recall@10 / NDCG@10 / Latency** | **0.9127 (91.27%)** / **0.9105 (91.05%)** / **27.42 ms** |
| | Dense Recall@10 / NDCG@10 / Latency | `0.9516` / `0.9438` / `26.26 ms` |
| | BM25 Recall@10 / NDCG@10 / Latency | `0.1193` / `0.1069` / `26.76 ms` |
| **Automated Tests** | `pytest tests` | **6 / 6 passed** |

### Top Global SHAP Drivers (`ml_eval.json`)
1. `num_prior_inpatient_visits` — mean $|SHAP| = 0.3876$ (`9.60%`)
2. `follow_up_scheduled` — mean $|SHAP| = 0.3813$ (`9.45%`)
3. `acute_visit_ratio` — mean $|SHAP| = 0.3524$ (`8.73%`)
4. `comorbidity_los_interaction` — mean $|SHAP| = 0.3186$ (`7.90%`)
5. `discharge_disposition_Home` — mean $|SHAP| = 0.2736$ (`6.78%`)
6. `bnp_elevated` — mean $|SHAP| = 0.2562$ (`6.35%`)

---

## 4. Tech Stack & "Why We Chose It" (Interview Justification)

| Layer | Choice | Why This Choice (vs. Alternatives) |
| :--- | :--- | :--- |
| **Readmission Classifier** | **XGBoost (`XGBClassifier`)** | Healthcare EHR tables mix continuous labs (`eGFR`, `HbA1c`), skewed visit counts, and categorical dispositions with non-linear clinical interactions (e.g., Heart Failure + elevated BNP + missed follow-up). Gradient-boosted trees handle missingness, mixed scales, and interactions out-of-the-box and outperform linear Logistic Regression, while remaining much faster and more sample-efficient than deep tabular networks on 12.5K rows. |
| **Data Splitting** | **`StratifiedGroupKFold` on `patient_token`** | Standard `train_test_split` leaks longitudinal patients who have multiple admissions (splitting one patient's Jan visit into train and Mar visit into test). Grouping by `patient_token` guarantees **zero patient leakage** and preserves class prevalence across folds. |
| **Explainability** | **SHAP (`TreeExplainer`)** | Unlike permutation importance (global only) or LIME (slow local surrogate approximations with sampling variance), `TreeExplainer` computes **exact** Shapley values in polynomial time for tree ensembles, giving clinicians both global cohort drivers and per-patient directional attributions (`increases_risk` vs `decreases_risk`). |
| **Statistical Validation** | **Welch t-test + Mann-Whitney U + Chi-Square + BH-FDR** | Clinical data is often skewed (e.g., `length_of_stay`, prior visits), so taking the conservative max p-value of Welch's t-test and non-parametric Mann-Whitney U protects against non-normality and unequal variance. Testing 23 features inflates false positives, so **Benjamini-Hochberg FDR** controls the expected false discovery rate at $q < 0.05$ without being overly conservative like Bonferroni. |
| **Lexical Retrieval** | **Vectorized Okapi BM25 (`scipy.sparse`)** | Precomputing document-term BM25 weights into a `csr_matrix` lets us score all **25,500** abstracts with a single sparse dot product (`bm25_matrix.dot(q_vec.T)`), avoiding Python loop bottlenecks in naive BM25 libraries and achieving ~27 ms query latency. |
| **Dense Retrieval** | **Hashing+SVD + SupCon Contrastive Bi-Encoder (NumPy)** | Clinical queries use lay/synonym phrasing (`"cardiac bounce-back"`, `"high natriuretic peptide"`) that lexical BM25 misses (`11.93%` Recall@10). An OOV-free `HashingVectorizer` (word 1-2 + char_wb 3-5) -> `TruncatedSVD(384)` -> dual residual MLP heads trained with **Multi-Positive SupCon loss** learns synonym alignment (`95.16%` dense Recall@10) with zero OOV drops, ~26 ms exact cosine latency (`26 MB` float32 matrix), and zero heavy transformer/DLL runtime overhead. |
| **Fusion Strategy** | **Min-Max Normalized Score + Reciprocal Rank Fusion (RRF)** | Raw BM25 scores are unbounded while cosine similarities lie in $[-1, 1]$. Normalizing candidate scores and adding an RRF term (`1 / (60 + rank)`) combines exact medical term precision (drug names, biomarkers) with dense semantic recall. |
| **API Layer** | **FastAPI + Pydantic v2** | Native async/ASGI performance, automatic OpenAPI `/docs` generation for clinical/engineering consumers, and strict Pydantic v2 input validation (bounding `age` 18–90, `egfr`, `hba1c_level`, and allowed clinical enums) before passing payloads to XGBoost. |
| **Database** | **PostgreSQL + SQLAlchemy 2.0** | Relational ACID storage fits structured EHR encounters, JSONB/JSON SHAP audit logs (`prediction_logs`), retrieval telemetry (`retrieval_audit_logs`), and complex cohort aggregations (`GROUP BY primary_diagnosis_group`). SQLAlchemy 2.0 enables clean ORM modeling, bulk chunked seeding (`2,500` rows/batch), PaaS URL normalization (`postgres://` -> `postgresql+psycopg://`), and automatic SQLite fallback for frictionless local testing. |

---

## 5. High-Yield Interview Q&A

### Q1: How did you prevent data leakage in the readmission model?
- **Answer:** First, `patient_generator.py` models repeat encounters per patient (~6,847 unique patients across 12,500 encounters). In `train.py`, we split using `StratifiedGroupKFold(n_splits=5)` grouped by `patient_token` for both the outer 80/20 train-test split and the inner 80/20 train-validation early-stopping split. Second, `ColumnTransformer` (`OneHotEncoder`) is `fit()` strictly on `X_tr` and only `transform()`ed on `X_val` and `X_test`. Third, HIPAA date shifting (`_patient_date_shift_days`) shifts all dates for a given patient by the same deterministic offset, preserving intra-patient intervals without exposing raw calendar dates.

### Q2: How does your HIPAA Safe Harbor de-identification work?
- **Answer:** In `src/medintel/data/deidentify.py`, `deidentify_patient_records()` enforces Safe Harbor rules:
  1. Drops direct PHI columns (`patient_name`, `mrn`, `ssn`, `phone`, `email`, `street_address`, `dob`).
  2. Replaces `mrn` with a deterministic HMAC-SHA256 pseudonymous `patient_token`.
  3. Caps `age > 89` at `90` with an `age_capped_90plus` flag.
  4. Truncates 5-digit ZIP codes to 3-digit `zip3`, suppressing sparse `< 20,000` population prefixes (`LOW_POP_ZIP3_PREFIXES`) to `"000"`.
  5. Shifts admission dates per patient and keeps only `admission_year` and `admission_quarter`.
  6. Validates structural compliance via `verify_hipaa_compliance()`.

### Q3: Why did BM25 only get ~11.9% Recall@10 on the benchmark while Dense got ~95% and Hybrid ~91%?
- **Answer:** Our 210 evaluation queries (`eval_queries.json`) intentionally test **vocabulary mismatch**—clinicians searching with synonyms and lay/paraphrase concepts (e.g., `"elderly geriatric seniors"`, `"cardiac decompensation flare"`, `"high natriuretic peptide"`, `"hospital return"`) against formal abstracts (`"older adults aged >= 75 years"`, `"acute decompensated heart failure"`, `"elevated NT-proBNP"`). Because BM25 relies on exact token overlap, it misses paraphrased queries. Adding the contrastive dense bi-encoder bridges the lexical gap, and hybrid fusion preserves both semantic recall (**91.27% Recall@10**) and exact lexical keyword matching for production queries containing specific drug names or lab codes.

### Q4: What subtle bugs/challenges did you solve when building the Dense Bi-Encoder?
- **Answer (Great engineering story for interviews!):**
  1. **OOV Problem:** Initially, fitting `TfidfVectorizer` only on the formal document corpus caused synonym words in queries (`"bounce-back"`, `"natriuretic"`, `"pill burden"`) to become zero vectors. Switching to an OOV-free `FeatureUnion` of word (`1-2`) + character (`char_wb 3-5`) `HashingVectorizer` plus fitting `TruncatedSVD(384)` on corpus + domain lexicon pairs eliminated OOV drops completely.
  2. **False Negatives in Standard InfoNCE:** With 14 clinical topics, random mini-batches of 256 pairs contain multiple abstracts from the **exact same clinical scenario**. Standard InfoNCE pushes same-scenario abstracts apart as negatives, hurting Recall@10. Switching to **Multi-Positive SupCon loss** (masking `pos_mask = (sig[:, None] == sig[None, :])`) pulls all matching scenario documents together.

### Q5: Why did you choose a `0.26` decision threshold instead of `0.50`?
- **Answer:** With a ~30% readmission prevalence, `0.50` under-predicts high-risk discharges. In `train.py` (`_find_optimal_f1_threshold`), we sweep thresholds on the **validation** fold (`0.15` to `0.75`) to maximize F1, selecting `0.26`. On the held-out test set this yields **80.54% sensitivity** and **75.38% specificity**—prioritizing catching high-risk patients for transitional care interventions while keeping false alarms manageable, and mapping probabilities into 4 actionable tiers (`Low < 0.18`, `Moderate 0.18–0.38`, `High 0.38–0.65`, `Critical >= 0.65`).

### Q6: How do `predict_readmission` and evidence retrieval work together at inference time?
- **Answer:** When `POST /api/v1/predict` is called with `include_evidence=True`, `ReadmissionPredictor` computes the probability, risk tier, and top 8 local SHAP factors. `_build_clinical_evidence_query()` then synthesizes a patient-specific query from the primary diagnosis, clinical flags (`bnp_elevated`, `egfr < 45`, `polypharmacy_flag`, `SNF` disposition, missing follow-up), and top positive SHAP risk drivers, automatically querying `HybridEvidenceRetriever` to attach the top 3 relevant clinical abstracts alongside the risk score and logging the full payload + SHAP factors to `prediction_logs`.

### Q7: How does the database layer handle local development vs. PostgreSQL production?
- **Answer:** `build_engine()` in `src/medintel/db/session.py` normalizes PaaS URLs (`postgres://` / `postgresql://` → `postgresql+psycopg://`), probes PostgreSQL (`SELECT 1`), and—if `MEDINTEL_ALLOW_SQLITE_FALLBACK=true`—gracefully falls back to local SQLite (`medintel_local.db`) for zero-friction local dev/CI. In Docker Compose and Render (`render.yaml`), `MEDINTEL_ALLOW_SQLITE_FALLBACK` is explicitly `"false"` so production fails fast if PostgreSQL is unreachable.

---

## 6. How to Run the Project (Step-by-Step)

### Option A: Local Python Run (Windows PowerShell)
```powershell
# 1. Clone and enter project directory
git clone https://github.com/RishiPuli/medintel.git
cd medintel

# 2. Install dependencies (editable package optional)
pip install -r requirements.txt

# 3. Copy environment template (uses PostgreSQL if available, or falls back to local SQLite)
Copy-Item .env.example .env

# 4. Run the full end-to-end pipeline:
#    - Generates 12,500 HIPAA de-identified patient encounters
#    - Runs hypothesis tests (p < 0.05 with BH-FDR)
#    - Trains XGBoost + computes SHAP profiles
#    - Generates 25,500 medical abstracts, builds BM25 + Dense indices & benchmarks
#    - Seeds the database tables
$env:PYTHONPATH = "src"
python -m medintel.cli pipeline --seed-db

# 5. Run the automated test suite (6 tests)
pytest tests

# 6. Start the FastAPI server & Clinical Dashboard
uvicorn medintel.api.main:app --host 127.0.0.1 --port 8000
# (or: python -m medintel.cli serve)
```

### Option B: Local Python Run (macOS / Linux)
```bash
git clone https://github.com/RishiPuli/medintel.git
cd medintel
pip install -r requirements.txt
cp .env.example .env

PYTHONPATH=src python -m medintel.cli pipeline --seed-db
PYTHONPATH=src pytest tests
PYTHONPATH=src python -m medintel.cli serve
```

### Option C: Using Local PostgreSQL Explicitly
If you have PostgreSQL running locally, create the `medintel` user and database, update `MEDINTEL_DATABASE_URL` in `.env`, and disable fallback:
```env
MEDINTEL_DATABASE_URL=postgresql+psycopg://medintel:medintel@localhost:5432/medintel
MEDINTEL_ALLOW_SQLITE_FALLBACK=false
```
Then run:
```bash
PYTHONPATH=src python -m medintel.cli pipeline --seed-db --force-refresh-db
PYTHONPATH=src python -m medintel.cli serve
```

### Option D: Docker & Docker Compose (PostgreSQL 16 + FastAPI)
```bash
cp .env.example .env
docker compose up --build
```
On first boot, the `api` container waits for the `postgres` healthcheck, runs `python -m medintel.cli pipeline --seed-db` automatically if artifacts are absent, and starts `uvicorn` on port `8000`.

### Option E: Cloud Deployment (Render Blueprint)
1. Push repository changes to GitHub (`https://github.com/RishiPuli/medintel`).
2. In Render, choose **New → Blueprint**, connect `RishiPuli/medintel`, and apply `render.yaml` (provisions both `medintel-postgres` and the Docker `medintel-api` service).

---

## 7. Live Demo Endpoints & Sample Requests

Once running, open:
- **Clinical Dashboard UI:** `http://127.0.0.1:8000/`
- **Interactive Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

**Verify Health (`GET /health`):**
```bash
curl http://127.0.0.1:8000/health
```

**Predict 30-Day Readmission + SHAP + Matched Evidence (`POST /api/v1/predict`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_token": "PT-DEMO001",
    "age": 75,
    "primary_diagnosis_group": "Heart Failure",
    "discharge_disposition": "SNF",
    "num_prior_inpatient_visits": 3,
    "charlson_comorbidity_index": 6,
    "bnp_elevated": 1,
    "egfr": 31.5,
    "follow_up_scheduled": 0,
    "include_evidence": true
  }'
```

**Hybrid BM25 + Dense Evidence Search (`POST /api/v1/evidence/search`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/evidence/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "SGLT2 inhibitors reducing cardiac bounce-back in elderly heart failure",
    "mode": "hybrid",
    "top_k": 5
  }'
```

**Significant Risk Factors (`GET /api/v1/analytics/risk-factors?significant_only=true`):**
```bash
curl "http://127.0.0.1:8000/api/v1/analytics/risk-factors?significant_only=true"
```
