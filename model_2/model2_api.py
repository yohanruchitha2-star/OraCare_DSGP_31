"""model2_api.py - the POST /predict-stage route for Model 2, written as a FastAPI router
so the group can add it to the shared backend with app.include_router(router)."""
import os
from typing import Literal, Optional

import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from audit_log import estimate_and_log
from estimate_stage import allowed_sites
from hooks import explain_with_agent2, get_shap

router = APIRouter()
BUNDLE_PATH = os.environ.get("MODEL2_BUNDLE", "model2_bundle.joblib")   # bundle stays out of the repo (SEER rules)
DB_PATH = os.environ.get("MODEL2_AUDIT_DB", "oracare_audit.db")         # audit log file, also out of the repo
_bundle = None                                                          # loaded once, on first request


def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(BUNDLE_PATH)
    return _bundle


class StageRequest(BaseModel):                                          # the four intake fields from the form
    age: float = Field(..., ge=0, le=120)                               # required
    gender: Literal["Female", "Male"]                                   # required
    subsite: str                                                        # required, one of GET /model2/subsites
    lesion_size_mm: Optional[float] = Field(None, ge=1, le=400)         # optional


@router.get("/model2/subsites")
def subsites():
    """Subsites the model knows, for the form's dropdown."""
    return {"subsites": allowed_sites(get_bundle())}


@router.post("/predict-stage")
def predict_stage(req: StageRequest):
    intake = {"age": req.age, "sex": req.gender, "site": req.subsite,    # names used by estimate_stage.py
              "tumor_mm": req.lesion_size_mm}
    try:
        result = estimate_and_log(intake, get_bundle(), DB_PATH)         # estimate, then write to the audit log
    except ValueError as e:                                              # e.g. unknown subsite
        raise HTTPException(status_code=422, detail=str(e))
    shap = None if result["abstained"] else get_shap(intake, result, get_bundle())   # no SHAP when abstained
    result["shap"] = shap
    result["explanation"] = explain_with_agent2({                        # None until Agent 2 is connected
        "abstained": result["abstained"], "stage_estimate": result["stage_estimate"],
        "scores": result["scores"], "shap": shap, "model_version": result["model_version"]})
    if result["abstained"]:
        result["message"] = "The system cannot estimate a stage from these details. Please see a clinician."
    return result