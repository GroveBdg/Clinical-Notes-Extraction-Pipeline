# Clinical Notes Extraction Pipeline

An LLM-powered pipeline for structured information extraction from clinical notes (MTSamples dataset), with automated dose validation against the OpenFDA API and field-level evaluation against manually annotated ground truth.

---

## Overview

The pipeline extracts five clinical fields from free-text medical transcriptions:

| Field | Description |
|---|---|
| **diagnosis** | Formal diagnoses from ASSESSMENT / IMPRESSION sections |
| **medicines** | Medications with dose, unit, frequency, and dose type |
| **allergies** | Documented drug and non-drug allergies |
| **recommendations** | Planned tests, procedures, consultations, and follow-up visits |
| **visit_dates** | Explicit calendar dates related to the current visit |

Each field is wrapped in an **ExtractedField** object with a **confidence** score (0.0–1.0) and a **maybe** flag for ambiguous extractions.

---

## Results

Evaluated on 50 manually annotated notes from the MTSamples dataset using soft matching (token overlap ≥ 0.6).

Model: **deepseek-ai/deepseek-v3.1-terminus** via NVIDIA NIM

| Field | Precision | Recall | F1 |
|---|---|---|---|
| diagnosis | 0.90 | 0.80 | **0.83** |
| medicines | 0.85 | 0.86 | **0.85** |
| allergies | 1.00 | 1.00 | **1.00** |
| recommendations | 0.77 | 0.64 | **0.68** |
| visit_dates | 0.38 | 0.38 | **0.38** |

---

## Architecture

```
Clinical Note (raw text)
        │
        ▼
  process_note()
        │
        ▼
  retry_clinical()  ──── up to 3 attempts
        │                └── feedback loop on failure
        ▼
   call_api()  ──── NVIDIA NIM endpoint
        │
        ▼
  parse_model_output()  ──── strips markdown, extracts JSON
        │
        ▼
   parse_response()  ──── dict → ClinicalNote (Pydantic validation)
        │
        ▼
   validate_note()
        └── validate_medication()
                └── get_dose_range_from_api()  ──── OpenFDA + LLM
                        └── DoseRange (Pydantic)
        │
        ▼
  clean_recommendations()  ──── post-processing filters
        │
        ▼
  ClinicalNote  ──── saved to results.json
```

---

## Project Structure

```
notebook/
├── Data preparation             — load, clean, explore MTSamples
├── Output schema                — Pydantic models
├── Normalization                — SYNONYM_MAP, CANONICAL_MAP, clean_recommendations
├── System prompt                — extraction rules and JSON schema
├── API & parsing                — call_api, parse_model_output, parse_response
├── Dose validation              — FDA API integration, safe dose ranges
├── Few-shot examples            — 2 annotated examples injected into prompt
├── Pipeline entry point         — process_note()
├── Ground truth                 — 50 manually annotated notes
├── Main loop                    — processes all 50 notes, saves to Drive
├── Evaluation                   — confidence, completeness, F1 metrics
├── Specialty comparison         — F1 broken down by medical specialty
└── Error analysis               — FN/FP analysis per note
```

---

## Pydantic Schema

```python
class ClinicalNote(BaseModel):
    diagnosis:        ExtractedField[list[str]]
    medicines:        ExtractedField[list[Medication]]
    allergies:        ExtractedField[list[str]]
    recommendations:  ExtractedField[list[str]]
    visit_dates:      ExtractedField[list[str]]
    patient_age:      ExtractedField[str]

class Medication(BaseModel):
    name:              str
    dose:              float | None
    unit:              str | None
    frequency:         str | None
    dose_type:         str | None   # starting / maintenance / booster / as needed / loading / taper / discontinued
    frequency_per_day: float | None
    dose_range:        DoseRange | None

class ExtractedField(BaseModel, Generic[T]):
    value:      T | None
    confidence: float        # 0.0 – 1.0
    maybe:      bool
```

---

## Evaluation

Metrics are computed with **soft matching** (token overlap ≥ 0.6) to handle minor phrasing differences between model output and ground truth.

```
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

Ground truth: 50 notes manually annotated across 10 medical specialties (Internal Medicine, Orthopedic, Neurology, Radiology, Gastroenterology, Urology, Obstetrics/Gynecology, Discharge Summary, Cardiovascular/Pulmonary, General Medicine).

---

## Dose Validation

For each extracted medication, the pipeline:

1. Queries the OpenFDA drug label API for dosage and administration text
2. Passes the text to the LLM to extract a structured `DoseRange` (min, max, unit)
3. Compares the extracted dose against a reference dictionary of safe therapeutic ranges
4. Emits a warning for doses outside the expected range, missing FDA data, or unknown drugs

Dose warnings do **not** block note processing — notes with unknown drug ranges are saved with a warning flag.

---

## Known Limitations

- Lifestyle and dietary recommendations are intentionally excluded (STRICT OVERRIDE RULE in system prompt)
- Medication names in PLAN sections are excluded from `recommendations` (MEDICATION EXCLUSION RULE)
- Notes without ASSESSMENT/IMPRESSION sections fall back to PAST MEDICAL HISTORY for diagnosis extraction
- Dates of past visits to other physicians are excluded from `visit_dates`
- FDA API returns `null` for many drugs — dose validation coverage is partial

---

## Dataset

[MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) — 4999 medical transcription samples across 40 specialties.

The pipeline is evaluated on a stratified sample of 50 notes covering the 10 most common specialties.
