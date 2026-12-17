# Biopsy-free clinical decision support for erythemato-squamous diseases

A research prototype for differential diagnosis of six erythemato-squamous diseases using fuzzy grading, symbolic rule-based reasoning, a statistical classifier and an independent biopsy-referral gate — requiring only 12 observable clinical features. It is not a validated clinical tool.

**Live demo:** [esd-nsai.streamlit.app](https://esd-nsai.streamlit.app/)

---

## Problem

Six skin diseases — psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, and pityriasis rubra pilaris — look clinically similar and traditionally require a skin biopsy for accurate differential diagnosis.

In rural or low-resource settings, biopsy facilities are often unavailable. A GP can observe clinical signs but cannot confirm the diagnosis.

**This system works without a biopsy.** It combines symbolic clinical knowledge (expert-encoded fuzzy rules) with a regularised statistical classifier trained on observable clinical features alone, and it reports when a biopsy is still advised.

---

## Dataset

[UCI Dermatology Dataset (id=33)](https://archive.ics.uci.edu/dataset/33/dermatology) — 366 patients, 34 features (12 clinical + 22 histopathological), 6 disease classes, CC BY 4.0.

This system uses **only the 12 clinical features** observable without biopsy.

---

## Architecture

```
12 Clinical Features (raw ordinal 0-3 / binary 0-1)
        ↓
[FuzzyGrader]      ordinal → float (0-1), age / 80
        ↓
[FeatureEngineer]  8 MI-selected clinical interaction features
        ↓
[Symbolic Engine]
  ├── RuleEngine        45 expert-encoded fuzzy rules, 4 evidence tiers
  ├── ConflictAnalyzer  conflict_load + contradiction_severity
  └── DiagnosticFSM     5-state diagnostic trajectory
        ↓
  9 Symbolic Outputs
        ↓
[CatBoost Classifier]  29 total features (12 fuzzy + 8 engineered + 9 symbolic)
        ↓
[BiopsyTriage]         SAFE_BIOPSY_FREE / UNCERTAIN / BIOPSY_ADVISED
```

### Evidence Tiers

| Tier | Weight | Meaning |
|------|--------|---------|
| A | 1.0 | Pathognomonic — highly disease-specific sign |
| B | 0.6 | Supportive — commonly associated |
| C | 0.3 | Auxiliary — weakly associated |
| D | 0.4 | Discriminating — competitor's sign present; reduces own disease score |

### Biopsy Triage Thresholds (fixed, not learned)

| Recommendation | Condition |
|---|---|
| SAFE_BIOPSY_FREE | certainty ≥ 0.75 AND conflict < 0.20 AND FSM = RESOLVED |
| UNCERTAIN | certainty ≥ 0.55 AND conflict < 0.40 |
| BIOPSY_ADVISED | otherwise |

---

## Three-Model Experimental Design

| Model | Features | Purpose |
|---|---|---|
| A | All 34 (clinical + histopathological) | Biopsy-assisted upper bound |
| B | 12 clinical only | Biopsy-free statistical baseline |
| C | 12 fuzzy + 8 engineered + 9 symbolic = 29 | Full system: rule outputs plus classifier |

### Results (Stratified 10-fold CV, RANDOM_STATE=42)

| Model | Accuracy | Macro F1 |
|---|---|---|
| A (biopsy-assisted) | 96.71% ± 1.66% | 0.9630 ± 0.0180 |
| B (clinical baseline) | 84.95% ± 6.01% | 0.8424 ± 0.0590 |
| **C (full system)** | **88.79% ± 3.34%** | **0.8850 ± 0.0336** |

Model B uses XGBoost and Model C uses CatBoost, so this comparison mixes the effect of the classifier with the effect of the features. With the same classifier, CatBoost on the 12 clinical signs alone reaches 89.07% ± 2.98%, which is not different from Model C (McNemar p = 1.00). Under nested cross-validation Model C reaches 87.43% against 89.07% for that baseline (p = 0.15). The improvement over Model B should therefore not be attributed to the symbolic features.

### Per-Class F1

| Disease | Model A | Model B | Model C |
|---|---|---|---|
| psoriasis | 1.0000 | 0.9364 | **0.9459** |
| seborrheic_dermatitis | 0.9091 | 0.6667 | **0.7619** |
| lichen_planus | 0.9930 | 0.9859 | **0.9787** |
| pityriasis_rosea | 0.8889 | 0.7619 | **0.8511** |
| chronic_dermatitis | 0.9905 | 0.7400 | **0.7963** |
| pityriasis_rubra_pilaris | 1.0000 | 0.9744 | **0.9756** |

---

## Ablation Study

Marginal contribution of each feature layer (controlled comparison using XGBoost; final system uses CatBoost):

| Configuration | Features | Accuracy | Std | Macro F1 |
|---|---|---|---|---|
| Fuzzy only | 12 | 86.34% | ±4.86% | 0.8575 |
| Fuzzy + Engineered | 20 | 86.34% | ±4.87% | 0.8531 |
| Fuzzy + Symbolic | 21 | 85.53% | **±2.66%** | 0.8495 |
| **Fuzzy + Eng + Sym (Model C)** | **29** | **86.61%** | **±3.55%** | **0.8619** |

**Reading the ablation:** With this fixed XGBoost configuration, the symbolic features barely move mean accuracy. Added to the graded signs alone they lower the fold-to-fold standard deviation (±4.86% → ±2.66%), but this is specific to that configuration: with CatBoost, the 29-feature model varied slightly more between folds than the 12-sign model (±3.34% against ±2.98%). We therefore do not claim that the symbolic layer improves accuracy or stability. What it adds is a per-patient reasoning trace and a referral signal that does not depend on the classifier.

---

## 12 Clinical Features

| Feature | Type | Clinical Role |
|---|---|---|
| erythema | ordinal 0-3 | Skin redness (inflammation marker) |
| scaling | ordinal 0-3 | Skin shedding (epidermal turnover) |
| definite_borders | ordinal 0-3 | Sharp lesion edge vs. diffuse margins |
| itching | ordinal 0-3 | Pruritus intensity (cardinal in LP and chronic derm) |
| koebner_phenomenon | binary | New lesions at trauma sites — specific to psoriasis and LP |
| polygonal_papules | binary | Flat-topped angular bumps — pathognomonic for lichen planus |
| follicular_papules | binary | Perifollicular papules — key sign of PRP |
| oral_mucosal_involvement | binary | Mouth lesions (Wickham's striae) — highly specific to LP |
| knee_elbow_involvement | binary | Extensor surface predilection — specific to psoriasis |
| scalp_involvement | binary | Scalp lesions — seborrheic derm and psoriasis |
| family_history | binary | Positive family history — strongest in psoriasis (HLA-Cw6) |
| age | continuous 0-80 | Age distribution differs markedly across diseases |

---

## Engineered Features (8, selected by mutual information ≥ 0.05)

| Feature | Formula | MI Score | Clinical Basis |
|---|---|---|---|
| lp_classic | polygonal × oral_mucosal | 0.414 | LP pathognomonic combination |
| no_specific_morphology | 1 − clip(polygonal + follicular + koebner) | 0.277 | Seb_derm / chronic_derm exclusion |
| itch_no_border | itching × (1 − definite_borders) | 0.260 | Chronic dermatitis pattern |
| prp_core | follicular × scaling | 0.242 | PRP signature |
| scale_erythema_ratio | scaling / (erythema + 0.01) | 0.183 | Psoriasis vs LP discriminator |
| inflammation_burden | (erythema + scaling + itching) / 9 | 0.134 | Overall severity |
| older_patient | 1 if age > 50 else 0 | 0.081 | PRP adult type / late-onset psoriasis |
| pso_triad | koebner × knee_elbow × family_history | 0.055 | Near-unique psoriasis combination |

---

## Rule Library (45 rules across 6 YAML files)

| File | Rules | Notable Rule |
|---|---|---|
| psoriasis.yaml | 8 | PSO_A02: family_history + koebner + knee_elbow (unique combo) |
| seborrheic_dermatitis.yaml | 7 | SEB_A02: scalp + itching + scaling triad |
| lichen_planus.yaml | 7 | LIC_A03: polygonal_papules alone (pathognomonic) |
| pityriasis_rosea.yaml | 7 | PIT_D02/D03: scalp and age penalisers |
| chronic_dermatitis.yaml | 8 | CHR_B03: high-itch triad; 4 D-tier exclusion rules |
| pityriasis_rubra_pilaris.yaml | 8 | PRP_A02: follicular_papules alone (pathognomonic) |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
# Launch the interactive diagnosis UI
streamlit run app.py

# All 48 unit tests
python -m pytest tests/ -v

# Full model comparison + McNemar test
python eval_run.py

# Ablation study (feature layer contribution)
python ablation.py

# Overfitting diagnostic (train vs val per fold)
python diagnose_fit.py

# Per-patient symbolic reasoning trace (10 patients)
python trace.py

# Feature MI scoring
python select_features.py

# Full analysis notebook (SHAP, biopsy triage, reasoning trace)
jupyter lab notebooks/analysis.ipynb
```

---

## Project Structure

```
esd-nsai/
├── requirements.txt
├── app.py                         Streamlit inference UI (live demo above)
├── rules/                         45 expert-encoded diagnostic YAML rules
├── src/
│   ├── data/loader.py             UCI fetch, imputation, class encoding
│   ├── grading/
│   │   ├── fuzzy_grader.py        Ordinal/binary/age → fuzzy float
│   │   └── feature_engineer.py   8 MI-selected interaction features
│   ├── symbolic/
│   │   ├── rule_engine.py         Fuzzy rule firing, certainty accumulation
│   │   ├── conflict.py            Conflict load + contradiction severity
│   │   ├── fsm.py                 5-state diagnostic FSM
│   │   └── pipeline.py            Symbolic engine → 9 outputs
│   ├── models/
│   │   ├── base.py                Shared params + cross-validation
│   │   ├── model_a.py             Biopsy-assisted baseline (34 features)
│   │   ├── model_b.py             Clinical-only baseline (12 features)
│   │   └── model_c.py             Full system (29 features)
│   ├── triage/biopsy_triage.py    Rule-based SAFE/UNCERTAIN/BIOPSY_ADVISED
│   └── evaluation/
│       ├── metrics.py             Comparison table, McNemar test, safety analysis
│       └── explainability.py      SHAP + imodels rule extraction
├── tests/                         48 unit tests (all passing)
├── eval_run.py                    Model A/B/C comparison + McNemar B vs C
├── ablation.py                    4-layer feature ablation study
├── diagnose_fit.py                Train vs val accuracy per fold
├── trace.py                       Per-patient symbolic reasoning trace
├── select_features.py             Mutual information scoring
└── notebooks/analysis.ipynb      End-to-end evaluation notebook
```

---

## What the system provides

1. **Rule-based certainty engine** — 45 rules with 4 evidence tiers encode dermatological criteria as computable certainty scores, not binary flags
2. **Diagnostic state machine** — a 5-state trajectory (EVIDENCE_SPARSE → HYPOTHESIS_FORMING → BUILDING → TENSION → RESOLVED) summarises the diagnostic situation explicitly
3. **Clinical feature engineering** — 8 interaction features grounded in dermatological co-occurrence patterns, selected by mutual information
4. **Per-patient reasoning trace** — each diagnosis lists fired rules, certainty scores, conflict load and state; auditable by a clinician
5. **Independent biopsy-referral gate** — SAFE_BIOPSY_FREE / UNCERTAIN / BIOPSY_ADVISED from the rule outputs only, with fixed thresholds that never see the classifier's prediction

---

## Limitations

- **Single, small dataset** — 366 patients from one public source (UCI Dermatology); no external or prospective validation
- **No accuracy gain from the symbolic layer** — with the same classifier, the 12-sign baseline does as well (see Results)
- **Gate evaluated internally only** — it clears 17 of 366 patients as SAFE_BIOPSY_FREE and the classifier was correct for all 17, but this is a check against dataset diagnoses, not a validation of the referral decision; its thresholds are fixed by design, not calibrated against clinician outcomes
- **Hand-set rule weights** — rule weights and tiers come from dermatological criteria and design judgement and were not calibrated
- **chronic_dermatitis** is the hardest class (F1 0.7963); the 12 clinical features cannot separate it well from overlapping diseases without histopathology

---

## Citation

UCI Dermatology Dataset: Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine, School of Information and Computer Science.
