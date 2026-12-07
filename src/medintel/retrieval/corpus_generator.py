"""25,000+ PubMed-style medical abstract corpus and graded IR evaluation benchmark generator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClinicalTopicSpec:
    subtopic_id: str
    specialty: str
    condition_terms: tuple[str, ...]
    condition_synonyms: tuple[str, ...]
    intervention_terms: tuple[str, ...]
    intervention_synonyms: tuple[str, ...]
    biomarker_terms: tuple[str, ...]
    biomarker_synonyms: tuple[str, ...]
    outcome_terms: tuple[str, ...]
    mesh_terms: str


COHORT_CONTEXTS: tuple[tuple[str, str], ...] = (
    ("older adults aged >= 75 years", "elderly geriatric seniors"),
    ("patients discharged to skilled nursing facilities", "SNF post-acute transfer"),
    ("safety-net hospital underserved populations", "socioeconomically vulnerable adults"),
    ("post-ICU step-down survivors", "critical care recovery"),
)

TOPIC_SPECS: tuple[ClinicalTopicSpec, ...] = (
    ClinicalTopicSpec(
        subtopic_id="hf_sglt2_readmit",
        specialty="Cardiology",
        condition_terms=("acute decompensated heart failure", "reduced ejection fraction HFrEF", "preserved ejection fraction HFpEF", "ischemic cardiomyopathy"),
        condition_synonyms=("cardiac decompensation flare", "systolic pump dysfunction", "stiff ventricle failure", "coronary heart failure"),
        intervention_terms=("empagliflozin initiation", "dapagliflozin discharge therapy", "sacubitril-valsartan titration", "loop diuretic decongestion"),
        intervention_synonyms=("SGLT2 inhibitor empagliflozin", "SGLT2 blockade dapagliflozin", "ARNI guideline therapy", "intravenous to oral furosemide"),
        biomarker_terms=("elevated NT-proBNP > 1200 pg/mL", "high-sensitivity troponin I", "cardiorenal creatinine rise", "serum sodium hyponatremia"),
        biomarker_synonyms=("high natriuretic peptide", "myocardial injury troponin", "worsening kidney creatinine", "low blood sodium"),
        outcome_terms=("30-day heart failure readmission", "cardiovascular rehospitalization"),
        mesh_terms="Heart Failure; Sodium-Glucose Transporter 2 Inhibitors; Patient Readmission; Natriuretic Peptide, Brain",
    ),
    ClinicalTopicSpec(
        subtopic_id="hf_telemonitoring_followup",
        specialty="Cardiology",
        condition_terms=("NYHA class III systolic failure", "chronic volume overload", "right ventricular congestion", "post-MI ventricular remodeling"),
        condition_synonyms=("advanced ambulatory heart failure", "fluid retention overload", "cor pulmonale right heart strain", "infarct cardiac remodeling"),
        intervention_terms=("7-day cardiology bridge clinic", "remote thoracic impedance telemonitoring", "nurse-led diuretic titration", "cardiac rehabilitation enrollment"),
        intervention_synonyms=("one-week transitional HF clinic", "home weight sensor monitoring", "outpatient fluid dose adjustment", "supervised exercise rehab"),
        biomarker_terms=("BNP congestion trajectory", "inferior vena cava plethora", "estimated plasma volume status", "potassium hypokalemia"),
        biomarker_synonyms=("serial natriuretic trend", "ultrasound venous congestion", "hemoconcentration plasma volume", "low serum potassium"),
        outcome_terms=("unplanned 30-day ED revisit", "all-cause 30-day hospital return"),
        mesh_terms="Heart Failure; Continuity of Patient Care; Telemedicine; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="copd_pulm_rehab",
        specialty="Pulmonology",
        condition_terms=("acute COPD exacerbation", "hypercapnic respiratory failure", "emphysema airflow limitation", "chronic bronchitis flare"),
        condition_synonyms=("obstructive lung flare-up", "CO2 retention breathing failure", "alveolar destruction emphysema", "airway mucus exacerbation"),
        intervention_terms=("inhaled LAMA LABA ICS triple therapy", "early pulmonary rehabilitation", "home non-invasive ventilation BiPAP", "systemic corticosteroid 5-day taper"),
        intervention_synonyms=("triple bronchodilator inhaler", "post-discharge lung exercise rehab", "nocturnal positive airway pressure", "short oral prednisone burst"),
        biomarker_terms=("blood eosinophil count >= 300 cells/uL", "arterial pCO2 > 50 mmHg", "elevated fibrinogen inflammation", "FEV1 < 35% predicted"),
        biomarker_synonyms=("eosinophilic airway marker", "elevated carbon dioxide tension", "systemic inflammatory fibrinogen", "severe spirometry obstruction"),
        outcome_terms=("30-day respiratory readmission", "time to severe AECOPD relapse"),
        mesh_terms="Pulmonary Disease, Chronic Obstructive; Pulmonary Rehabilitation; Bronchodilator Agents; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="ckd_finerenone_egfr",
        specialty="Nephrology",
        condition_terms=("chronic kidney disease stage 4", "diabetic nephropathy", "acute-on-chronic renal injury", "cardiorenal syndrome type 2"),
        condition_synonyms=("advanced renal insufficiency", "diabetes-related kidney damage", "worsening kidney failure", "heart-kidney crosstalk impairment"),
        intervention_terms=("finerenone nonsteroidal MRA", "ACEi/ARB RAAS optimization", "nephrology discharge co-management", "patiromer potassium binder"),
        intervention_synonyms=("selective mineralocorticoid blocker", "renin-angiotensin kidney blockade", "specialist renal clinic follow-up", "hyperkalemia binder therapy"),
        biomarker_terms=("eGFR < 30 mL/min/1.73m2", "urine albumin-creatinine ratio UACR > 300", "serum potassium > 5.3 mEq/L", "cystatin C filtration drop"),
        biomarker_synonyms=("severely reduced glomerular filtration", "heavy proteinuria albuminuria", "elevated blood potassium", "renal cystatin clearance decline"),
        outcome_terms=("30-day electrolyte or renal readmission", "cardiorenal hospitalization avoidance"),
        mesh_terms="Renal Insufficiency, Chronic; Glomerular Filtration Rate; Mineralocorticoid Receptor Antagonists; Albuminuria",
    ),
    ClinicalTopicSpec(
        subtopic_id="sepsis_lactate_bundle",
        specialty="Infectious Disease",
        condition_terms=("septic shock", "gram-negative bacteremia", "urosepsis systemic infection", "post-sepsis immunosuppression"),
        condition_synonyms=("distributive infection shock", "bloodstream bacterial infection", "urinary tract systemic sepsis", "post-sepsis vulnerability"),
        intervention_terms=("1-hour broad-spectrum antibiotic bundle", "procalcitonin-guided de-escalation", "balanced Ringer lactate resuscitation", "infectious disease transition consult"),
        intervention_synonyms=("rapid sepsis antimicrobial protocol", "biomarker antibiotic stop rule", "isotonic crystalloid fluid therapy", "ID specialist follow-up"),
        biomarker_terms=("serum lactate clearance > 15%", "procalcitonin > 2.0 ng/mL", "SOFA organ dysfunction >= 6", "neutrophil-to-lymphocyte ratio"),
        biomarker_synonyms=("normalized blood lactic acid", "bacterial infection procalcitonin", "high multiorgan failure score", "immune leukocyte stress ratio"),
        outcome_terms=("30-day recurrent sepsis readmission", "28-day survival without bounce-back"),
        mesh_terms="Sepsis; Lactic Acid; Procalcitonin; Anti-Bacterial Agents; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="diabetes_hba1c_transition",
        specialty="Endocrinology",
        condition_terms=("uncontrolled type 2 diabetes", "diabetic ketoacidosis DKA", "steroid-induced hyperglycemia", "severe inpatient hypoglycemia"),
        condition_synonyms=("poorly controlled blood sugar", "acidotic hyperglycemic crisis", "glucocorticoid elevated glucose", "dangerous low glucose episode"),
        intervention_terms=("basal-bolus insulin simplification", "continuous glucose monitoring CGM", "GLP-1 receptor agonist initiation", "diabetes educator telehealth"),
        intervention_synonyms=("streamlined discharge insulin plan", "wearable glucose sensor", "incretin semaglutide therapy", "remote glycemic coaching"),
        biomarker_terms=("HbA1c >= 9.0%", "glycemic coefficient of variation > 36%", "nocturnal glucose < 70 mg/dL", "beta-hydroxybutyrate ketosis"),
        biomarker_synonyms=("elevated glycated hemoglobin", "erratic blood sugar swings", "overnight low sugar events", "blood ketone elevation"),
        outcome_terms=("30-day dysglycemia readmission", "hypoglycemic ED visit prevention"),
        mesh_terms="Diabetes Mellitus, Type 2; Glycated Hemoglobin; Insulin; Hypoglycemia; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="geriatrics_polypharmacy",
        specialty="Geriatrics",
        condition_terms=("geriatric frailty syndrome", "hospital-acquired delirium", "orthostatic fall injury", "high-risk polypharmacy burden"),
        condition_synonyms=("elderly physical vulnerability", "acute inpatient confusion", "postural blood pressure dizziness fall", "excessive medication complexity"),
        intervention_terms=("pharmacist STOPP/START deprescribing", "comprehensive geriatric assessment", "anticholinergic medication weaning", "home safety physical therapy"),
        intervention_synonyms=("clinical pharmacist med pruning", "multidomain elder evaluation", "stopping sedating anticholinergics", "in-home fall prevention PT"),
        biomarker_terms=("polypharmacy >= 12 active drugs", "anticholinergic cognitive burden >= 3", "clinical frailty scale >= 6", "orthostatic SBP drop >= 20 mmHg"),
        biomarker_synonyms=("high daily pill burden", "neurocognitive drug side-effect load", "severe frailty index score", "standing blood pressure drop"),
        outcome_terms=("30-day adverse drug event readmission", "fall and delirium rehospitalization"),
        mesh_terms="Polypharmacy; Deprescriptions; Aged; Medication Reconciliation; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="care_transitions_snf",
        specialty="Care Transitions",
        condition_terms=("complex medical-surgical discharge", "skilled nursing facility transfer", "high LACE index admission", "fragmented primary care access"),
        condition_synonyms=("complicated hospital release", "post-acute nursing home handoff", "high-risk utilization score", "unconnected outpatient care"),
        intervention_terms=("Project RED structured checklist", "72-hour post-discharge nurse call", "warm clinician-to-SNF handoff", "bedside meds-to-beds delivery"),
        intervention_synonyms=("standardized discharge bundle", "three-day telephone follow-up", "direct provider transition signout", "pharmacy bedside prescription fill"),
        biomarker_terms=("LACE score >= 11", "Charlson comorbidity index >= 5", "unscheduled follow-up gap > 14 days", "prior 6-month inpatient visits >= 2"),
        biomarker_synonyms=("elevated readmission risk score", "severe multimorbidity count", "delayed clinic appointment", "frequent recent hospitalizations"),
        outcome_terms=("30-day transitional bounce-back", "avoidable SNF-to-hospital transfer"),
        mesh_terms="Patient Discharge; Skilled Nursing Facilities; Transitional Care; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="pneumonia_stewardship",
        specialty="Pulmonology",
        condition_terms=("community-acquired pneumonia CAP", "aspiration pneumonitis", "multilobar bacterial pneumonia", "post-viral secondary pneumonia"),
        condition_synonyms=("outpatient-acquired lung infection", "swallow-related lung inflammation", "bilateral severe chest infection", "influenza bacterial superinfection"),
        intervention_terms=("5-day short-course beta-lactam", "early IV-to-oral antibiotic switch", "pneumococcal PCV20 vaccination", "incentive spirometry mobilization"),
        intervention_synonyms=("brief targeted antibiotic regimen", "step-down oral antimicrobials", "inpatient pneumonia vaccine", "early chest physiotherapy"),
        biomarker_terms=("CURB-65 severity score >= 3", "procalcitonin < 0.25 ng/mL", "CRP resolution > 50%", "room air SpO2 < 90%"),
        biomarker_synonyms=("high pneumonia severity score", "low bacterial biomarker", "falling C-reactive protein", "resting oxygen desaturation"),
        outcome_terms=("30-day pneumonia relapse readmission", "C. difficile and length of stay reduction"),
        mesh_terms="Pneumonia; Antimicrobial Stewardship; Length of Stay; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="gi_bleed_anticoag",
        specialty="Gastroenterology",
        condition_terms=("upper gastrointestinal hemorrhage", "peptic ulcer bleeding", "DOAC-associated lower GI bleed", "cirrhotic variceal hemorrhage"),
        condition_synonyms=("stomach and duodenal bleeding", "gastric ulcer blood loss", "blood thinner intestinal bleed", "liver portal hypertension bleed"),
        intervention_terms=("urgent endoscopy < 24 hours", "high-dose PPI infusion step-down", "risk-stratified anticoagulation restart", "endoscopic band ligation"),
        intervention_synonyms=("early upper GI scope hemostasis", "proton pump inhibitor acid block", "timed resumption of blood thinners", "variceal rubber band therapy"),
        biomarker_terms=("hemoglobin nadir < 8.0 g/dL", "Glasgow-Blatchford score >= 7", "supratherapeutic INR > 3.5", "BUN-to-creatinine ratio > 30"),
        biomarker_synonyms=("severe acute anemia", "high GI bleed risk score", "excessive warfarin anticoagulation", "elevated urea nitrogen ratio"),
        outcome_terms=("30-day recurrent GI hemorrhage", "thromboembolic vs rebleed balance"),
        mesh_terms="Gastrointestinal Hemorrhage; Anticoagulants; Hemoglobins; Endoscopy, Gastrointestinal",
    ),
    ClinicalTopicSpec(
        subtopic_id="stroke_secondary_prev",
        specialty="Neurology",
        condition_terms=("acute ischemic stroke", "high-risk transient ischemic attack", "cardioembolic atrial fibrillation stroke", "lacunar subcortical infarct"),
        condition_synonyms=("cerebral arterial blockage", "warning mini-stroke TIA", "heart-rhythm brain clot", "small-vessel deep stroke"),
        intervention_terms=("21-day dual antiplatelet DAPT", "high-intensity atorvastatin 80mg", "bedside dysphagia swallow screen", "implantable loop recorder monitoring"),
        intervention_synonyms=("short aspirin plus clopidogrel", "maximal statin lipid lowering", "speech-pathology aspiration check", "long-term AFib rhythm patch"),
        biomarker_terms=("NIHSS severity score >= 6", "LDL-C > 100 mg/dL", "left atrial enlargement on echo", "carotid stenosis >= 70%"),
        biomarker_synonyms=("moderate neurological deficit", "elevated bad cholesterol", "dilated atrium clot risk", "severe neck artery narrowing"),
        outcome_terms=("30-day aspiration or stroke readmission", "90-day functional independence"),
        mesh_terms="Ischemic Stroke; Platelet Aggregation Inhibitors; Secondary Prevention; Aspiration Pneumonia",
    ),
    ClinicalTopicSpec(
        subtopic_id="orthopedic_eras_vte",
        specialty="Orthopedics",
        condition_terms=("total knee arthroplasty", "total hip replacement", "geriatric fragility hip fracture", "lumbar spine decompression"),
        condition_synonyms=("knee joint replacement surgery", "hip prosthetic arthroplasty", "osteoporotic hip break repair", "spinal stenosis surgical release"),
        intervention_terms=("ERAS enhanced recovery pathway", "apixaban VTE thromboprophylaxis", "multimodal opioid-sparing analgesia", "post-op day-0 ambulation"),
        intervention_synonyms=("fast-track surgical recovery", "oral factor Xa clot prevention", "non-narcotic pain regimen", "same-day physical mobilization"),
        biomarker_terms=("elevated postoperative D-dimer", "perioperative hemoglobin drop > 3 g/dL", "morphine milligram equivalents > 50", "albumin < 3.2 g/dL malnutrition"),
        biomarker_synonyms=("clotting fibrin D-dimer spike", "surgical blood count decrease", "high opioid narcotic exposure", "low nutritional protein albumin"),
        outcome_terms=("30-day VTE or surgical readmission", "opioid ileus and delirium reduction"),
        mesh_terms="Arthroplasty, Replacement; Enhanced Recovery After Surgery; Venous Thromboembolism; Analgesics",
    ),
    ClinicalTopicSpec(
        subtopic_id="oncology_febrile_neutropenia",
        specialty="Oncology",
        condition_terms=("chemotherapy febrile neutropenia", "metastatic solid tumor acute care", "checkpoint inhibitor colitis", "malignant pleural effusion"),
        condition_synonyms=("chemo low white cell fever", "advanced cancer symptom crisis", "immunotherapy bowel inflammation", "cancer chest fluid accumulation"),
        intervention_terms=("MASCC low-risk outpatient pathway", "pegfilgrastim G-CSF prophylaxis", "oncology urgent symptom clinic", "early palliative care integration"),
        intervention_synonyms=("home oral antibiotic neutropenia plan", "white blood cell growth factor", "same-day cancer triage unit", "supportive symptom management"),
        biomarker_terms=("absolute neutrophil count < 500", "lactate dehydrogenase LDH > 400", "CRP > 100 mg/L", "ECOG performance status >= 2"),
        biomarker_synonyms=("profound neutropenia count", "high tumor turnover LDH", "marked C-reactive inflammation", "reduced cancer functional status"),
        outcome_terms=("30-day unplanned oncology readmission", "preventable emergency department visit"),
        mesh_terms="Febrile Neutropenia; Medical Oncology; Emergency Service, Hospital; Patient Readmission",
    ),
    ClinicalTopicSpec(
        subtopic_id="preventive_sdoh_navigation",
        specialty="Preventive Medicine",
        condition_terms=("housing and food insecurity", "transportation barrier post-discharge", "low health literacy medication error", "primary care access desert"),
        condition_synonyms=("unstable shelter and nutrition", "lack of clinic transit", "confusion over discharge instructions", "medically underserved neighborhood"),
        intervention_terms=("community health worker CHW navigation", "medically tailored meal delivery", "hospital-based pharmacy copay voucher", "EHR Z-code social referral"),
        intervention_synonyms=("lay navigator home visits", "home-delivered therapeutic food", "free 30-day starter prescriptions", "automated social work linkage"),
        biomarker_terms=("area deprivation index ADI >= 85", "proportion of days covered PDC < 75%", "no-show clinic rate > 30%", "food insecurity screen positive"),
        biomarker_synonyms=("high neighborhood deprivation score", "poor pharmacy refill adherence", "frequent missed appointments", "hunger screening positive"),
        outcome_terms=("30-day avoidable equity readmission", "14-day primary care linkage"),
        mesh_terms="Social Determinants of Health; Community Health Workers; Health Equity; Patient Readmission",
    ),
)

JOURNALS = (
    "New England Journal of Medicine",
    "JAMA Internal Medicine",
    "The Lancet",
    "BMJ",
    "Circulation",
    "Journal of the American College of Cardiology",
    "American Journal of Respiratory and Critical Care Medicine",
    "Kidney International",
    "Diabetes Care",
    "Journal of Hospital Medicine",
    "Annals of Internal Medicine",
    "PLOS Medicine",
)

STUDY_DESIGNS = (
    "multicenter randomized controlled trial",
    "prospective observational cohort study",
    "retrospective electronic health record analysis",
    "pragmatic stepped-wedge implementation trial",
    "systematic review and individual-patient meta-analysis",
)


def generate_medical_abstracts_corpus(
    n_abstracts: int = 25500,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate 25,000+ structured medical abstracts + graded evaluation queries."""
    rng = np.random.default_rng(seed)
    n_topics = len(TOPIC_SPECS)

    rows: list[dict[str, Any]] = []
    # Map (subtopic_id, cond_idx, intv_idx, biom_idx, ctx_idx) -> list[pmid]
    scenario_to_pmids: dict[tuple[str, int, int, int, int], list[str]] = {}
    # Map (subtopic_id, cond_idx, intv_idx) -> list[pmid]
    pair_to_pmids: dict[tuple[str, int, int], list[str]] = {}

    for i in range(n_abstracts):
        topic = TOPIC_SPECS[i % n_topics]
        # Deterministic scenario cycling + slight jitter ensures ~6-8 docs per fine-grained scenario
        slot = i // n_topics
        cond_idx = slot % len(topic.condition_terms)
        intv_idx = (slot // 4) % len(topic.intervention_terms)
        biom_idx = (slot // 16) % len(topic.biomarker_terms)
        ctx_idx = (slot // 64) % len(COHORT_CONTEXTS)
        outc_idx = int(rng.integers(0, len(topic.outcome_terms)))

        cond = topic.condition_terms[cond_idx]
        intv = topic.intervention_terms[intv_idx]
        biom = topic.biomarker_terms[biom_idx]
        ctx_formal, _ = COHORT_CONTEXTS[ctx_idx]
        outc = topic.outcome_terms[outc_idx]

        design = STUDY_DESIGNS[int(rng.integers(0, len(STUDY_DESIGNS)))]
        journal = JOURNALS[int(rng.integers(0, len(JOURNALS)))]
        pub_year = int(rng.integers(2016, 2027))
        n_patients = int(rng.integers(320, 18500))
        effect_hr = round(float(rng.uniform(0.58, 0.86)), 2)
        ci_low = round(effect_hr - float(rng.uniform(0.05, 0.11)), 2)
        ci_high = round(effect_hr + float(rng.uniform(0.05, 0.11)), 2)
        p_exp = int(rng.integers(2, 6))
        p_str = f"p < 0.00{p_exp}" if p_exp <= 4 else "p = 0.012"
        pct_rel = int(round((1.0 - effect_hr) * 100))

        pmid = f"PMID-{30000001 + i}"
        title = (
            f"{intv.capitalize()} and {outc} among {ctx_formal} with {cond}: "
            f"a {design}"
        )
        abstract_text = (
            f"BACKGROUND: Among {ctx_formal}, patients hospitalized with {cond} and {biom} "
            f"face substantial risk of {outc}. "
            f"METHODS: We conducted a {design} evaluating {intv} across {n_patients:,} "
            f"{ctx_formal} presenting with {cond} and stratified by {biom}. "
            f"RESULTS: Compared with usual care, {intv} reduced {outc} by {pct_rel}% "
            f"(adjusted HR {effect_hr:.2f}, 95% CI {ci_low:.2f}-{ci_high:.2f}, {p_str}). "
            f"Benefit was most pronounced in {ctx_formal} exhibiting {biom}. "
            f"CONCLUSION: Standardizing {intv} during discharge care improves {outc} "
            f"in {cond}."
        )

        rows.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract_text": abstract_text,
                "specialty": topic.specialty,
                "subtopic_id": topic.subtopic_id,
                "journal": journal,
                "pub_year": pub_year,
                "mesh_terms": topic.mesh_terms,
            }
        )

        scen_key = (topic.subtopic_id, cond_idx, intv_idx, biom_idx, ctx_idx)
        scenario_to_pmids.setdefault(scen_key, []).append(pmid)
        pair_key = (topic.subtopic_id, cond_idx, intv_idx)
        pair_to_pmids.setdefault(pair_key, []).append(pmid)

    corpus_df = pd.DataFrame(rows)

    # Build 210 held-out clinical evaluation queries using clinical synonyms & mixed lexical phrasing
    eval_queries: list[dict[str, Any]] = []
    q_counter = 1
    for topic in TOPIC_SPECS:
        for variant_idx in range(15):
            cond_idx = variant_idx % len(topic.condition_terms)
            intv_idx = (variant_idx * 3 + 1) % len(topic.intervention_terms)
            biom_idx = (variant_idx * 2 + 1) % len(topic.biomarker_terms)
            ctx_idx = variant_idx % len(COHORT_CONTEXTS)

            _, ctx_syn = COHORT_CONTEXTS[ctx_idx]
            cond_syn = topic.condition_synonyms[cond_idx]
            intv_syn = topic.intervention_synonyms[intv_idx]
            biom_syn = topic.biomarker_synonyms[biom_idx]
            cond_exact = topic.condition_terms[cond_idx]
            intv_exact = topic.intervention_terms[intv_idx]
            biom_exact = topic.biomarker_terms[biom_idx]
            ctx_exact, _ = COHORT_CONTEXTS[ctx_idx]

            # Mix natural paraphrases and partial clinical anchors to test BM25 + Dense synergy
            if variant_idx % 3 == 0:
                query_text = (
                    f"{intv_syn} for {cond_syn} in {ctx_syn} with {biom_syn} "
                    f"to prevent hospital return"
                )
            elif variant_idx % 3 == 1:
                query_text = (
                    f"{intv_exact} reducing readmission among {ctx_exact} having "
                    f"{cond_syn} and {biom_syn}"
                )
            else:
                query_text = (
                    f"discharge outcomes of {intv_syn} for {cond_exact} patients "
                    f"in {ctx_syn} with {biom_exact}"
                )

            scen_key = (topic.subtopic_id, cond_idx, intv_idx, biom_idx, ctx_idx)
            exact_pmids = scenario_to_pmids.get(scen_key, [])

            qrels: dict[str, int] = {p: 3 for p in exact_pmids[:8]}

            if not qrels:
                continue

            eval_queries.append(
                {
                    "query_id": f"Q-{q_counter:03d}",
                    "query": query_text,
                    "specialty": topic.specialty,
                    "subtopic_id": topic.subtopic_id,
                    "qrels": qrels,
                }
            )
            q_counter += 1

    return corpus_df, eval_queries


def build_and_save_corpus(
    corpus_csv_path: Path,
    eval_queries_path: Path,
    n_abstracts: int = 25500,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate and persist the 25K+ medical abstracts CSV and evaluation qrels JSON."""
    corpus_df, eval_queries = generate_medical_abstracts_corpus(
        n_abstracts=n_abstracts,
        seed=seed,
    )
    corpus_csv_path.parent.mkdir(parents=True, exist_ok=True)
    eval_queries_path.parent.mkdir(parents=True, exist_ok=True)

    corpus_df.to_csv(corpus_csv_path, index=False)
    eval_queries_path.write_text(json.dumps(eval_queries, indent=2), encoding="utf-8")
    return corpus_df, eval_queries
