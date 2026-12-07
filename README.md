# MedIntel — Healthcare Intelligence & Predictive Analytics Platform

MedIntel is an end-to-end clinical intelligence platform combining **30-day hospital readmission prediction (XGBoost + SHAP)**, **statistical hypothesis testing ($p < 0.05$ with Benjamini-Hochberg FDR)**, **hybrid lexical + dense vector medical evidence retrieval (Okapi BM25 + SupCon Bi-Encoder)**, and a **FastAPI + PostgreSQL** serving stack with an interactive clinical dashboard.

---

## Verified Benchmark Results

| Component | Dataset / Scope | Metric | Observed Result |
| :--- | :--- | :--- | :--- |
| **30-Day Readmission (XGBoost)** | 12,500 HIPAA de-identified encounters (6,847 unique patients, `StratifiedGroupKFold` 80/20 split) | **ROC-AUC** | **0.8600 (86.0%)** |
| | | **PR-AUC / Brier Score** | **0.7656 / 0.1307** |
| | | **Sensitivity / Specificity** | **80.54% / 75.38%** |
| **Hybrid Evidence Retrieval** | 25,500 medical abstracts across 14 clinical subtopics, 210 graded clinical queries | **Recall@10** | **0.9127 (91.27%)** |
| | | **NDCG@10** | **0.9105 (91.05%)** |
| | | **Avg Query Latency** | **27.42 ms** |
| **Hypothesis Testing** | 23 clinical & utilization risk factors (Welch t-test, Mann-Whitney U, Chi-Square + BH-FDR) | **Significant ($q < 0.05$)** | **19 / 23 features** |

### Top Global SHAP Risk Drivers
1. `num_prior_inpatient_visits` (mean $|SHAP| = 0.388$, 9.60%)
2. `follow_up_scheduled` (mean $|SHAP| = 0.381$, 9.45%)
3. `acute_visit_ratio` (mean $|SHAP| = 0.352$, 8.73%)
4. `comorbidity_los_interaction` (mean $|SHAP| = 0.319$, 7.90%)
5. `discharge_disposition_Home` (mean $|SHAP| = 0.274$, 6.78%)
6. `bnp_elevated` (mean $|SHAP| = 0.256$, 6.35%)

---

## Architecture

```
medintel/
├── src/medintel/
│   ├── analytics/
│   │   └── hypothesis_testing.py   # Welch t-test, Mann-Whitney U, Chi-Square & BH-FDR
│   ├── api/
│   │   ├── main.py                 # FastAPI endpoints & static clinical dashboard
│   │   ├── schemas.py              # Pydantic v2 request/response contracts
│   │   ├── services.py             # Runtime loader for XGBoost + Hybrid Retriever
│   │   └── static/index.html       # Interactive Readmission, SHAP & Evidence UI
│   ├── data/
│   │   ├── deidentify.py           # HIPAA Safe Harbor de-identification & audit
│   │   └── patient_generator.py    # 12.5K+ longitudinal EHR cohort generator
│   ├── db/
│   │   ├── models.py               # SQLAlchemy 2.0 ORM schema (PostgreSQL primary)
│   │   └── session.py              # PostgreSQL engine + SQLite fallback + bulk seeder
│   ├── ml/
│   │   ├── features.py             # Clinical interaction features
│   │   ├── train.py                # Patient-grouped XGBoost training + SHAP profiling
│   │   └── explain.py              # Real-time inference + local SHAP attributions
│   ├── retrieval/
│   │   ├── corpus_generator.py     # 25.5K+ PubMed-style abstracts + 210 graded queries
│   │   ├── bm25.py                 # Vectorized scipy-sparse Okapi BM25 index
│   │   ├── dense.py                # Hashing+SVD + SupCon Contrastive Bi-Encoder
│   │   └── hybrid.py               # Score normalization + RRF fusion + IR evaluation
│   ├── cli.py                      # End-to-end CLI (`pipeline`, `serve`, `eval-retrieval`)
│   └── config.py                   # Environment-driven configuration
├── tests/                          # Unit & API integration pytest suite
├── docker-compose.yml              # PostgreSQL 16 + FastAPI container stack
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Local Python Execution

```bash
pip install -r requirements.txt
# Run full data generation, hypothesis tests, XGBoost+SHAP training,
# 25.5K abstract indexing, IR evaluation, and DB seeding:
PYTHONPATH=src python -m medintel.cli pipeline --seed-db

# Launch FastAPI server + interactive dashboard at http://localhost:8000
PYTHONPATH=src python -m medintel.cli serve
```

### 2. PostgreSQL + Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- **Clinical Dashboard:** `http://localhost:8000/`
- **Interactive OpenAPI Docs:** `http://localhost:8000/docs`

### 3. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness check (DB backend, record counts, model/index status) |
| `GET` | `/api/v1/analytics/summary` | Cohort KPIs, diagnosis readmission breakdown, ML & IR benchmarks |
| `GET` | `/api/v1/analytics/risk-factors` | Hypothesis tests ($p < 0.05$, BH-FDR) & global SHAP feature importance |
| `GET` | `/api/v1/patients` | Paginated, filterable de-identified patient encounters |
| `POST` | `/api/v1/predict` | Predict 30-day readmission risk, local SHAP factors, and matched evidence |
| `POST` | `/api/v1/predict/batch` | Batch encounter risk scoring |
| `GET` | `/api/v1/predictions` | Audit log of scored predictions persisted in DB |
| `POST` | `/api/v1/evidence/search` | Hybrid BM25 + Dense search (`mode`: `hybrid`, `bm25`, `dense`) |
| `GET` | `/api/v1/evidence/{pmid}` | Retrieve full medical abstract metadata by PMID |

---

## Running Tests

```bash
PYTHONPATH=src pytest tests
```
