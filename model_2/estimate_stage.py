"""estimate_stage.py - Model 2: stage-category estimation.
A triage estimate from patient-available details. It is not a diagnosis."""
import joblib
import numpy as np
import pandas as pd

MODEL_VERSION = "model2-A_intake-oral8-alpha0.75-thr0.50"
NOTE = "Triage estimate, not a diagnosis. Please see a clinician."


def load_model(path):
    """Load the saved bundle (model, calibrator, prior, alpha, threshold, columns)."""
    return joblib.load(path)


def allowed_sites(bundle):
    """List the sites the model knows, read from its own column names."""
    return sorted(c[len("site_"):] for c in bundle["columns"] if c.startswith("site_"))


def _clean(intake, bundle):
    """Check the inputs and return clean values. Raises ValueError if invalid."""
    try:
        age = float(intake["age"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("age is required and must be a number")
    if not 0 <= age <= 120:
        raise ValueError("age must be between 0 and 120")

    sex = intake.get("sex")
    if sex not in ("Female", "Male"):
        raise ValueError("sex must be 'Female' or 'Male'")

    site = intake.get("site")
    if site not in allowed_sites(bundle):
        raise ValueError("site must be one of: " + ", ".join(allowed_sites(bundle)))

    size = intake.get("tumor_mm")
    if size is None or size == "":
        size = np.nan
    else:
        try:
            size = float(size)
        except (TypeError, ValueError):
            raise ValueError("tumor_mm must be a number or left blank")
        if not 1 <= size <= 400:
            raise ValueError("tumor_mm must be between 1 and 400")

    return {"age_num": min(age, 92.0), "tumor_mm": size, "sex": sex, "site": site}


def estimate_stage(intake, bundle):
    """Return a stage-category estimate, a confidence score and an abstain flag."""
    c = _clean(intake, bundle)
    row = pd.DataFrame([c])
    X = (pd.get_dummies(row, columns=["sex", "site"])
           .reindex(columns=bundle["columns"], fill_value=0)
           .astype(float))

    p = bundle["calibrator"].predict_proba(X)
    q = p / bundle["prior"] ** bundle["alpha"]
    q = q / q.sum(axis=1, keepdims=True)

    classes = bundle["classes"]
    score = float(q.max())
    best = str(classes[int(q.argmax())])
    abstained = score < bundle["threshold"]

    return {
        "stage_estimate": None if abstained else best,
        "abstained": abstained,
        "confidence_score": round(score, 3),
        "scores": {str(k): round(float(v), 3) for k, v in zip(classes, q[0])},
        "tumor_size_provided": not np.isnan(c["tumor_mm"]),
        "model_version": MODEL_VERSION,
        "note": NOTE,
    }