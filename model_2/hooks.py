"""hooks.py - two placeholders the group still has to agree on. Both return None for now."""


def get_shap(intake, result, bundle):
    """TODO: return SHAP values for the four inputs, e.g. {"age": 0.12, "site": -0.30, ...}.
    Only called when the model answered. Needs a background sample, which cannot be committed (SEER rules)."""
    return None


def explain_with_agent2(payload):
    """TODO: send the payload to Agent 2 (Grok explainer) and return its plain-language text.
    payload = {"abstained", "stage_estimate", "scores", "shap", "model_version"}. Agent 2 also logs model_version to MLflow."""
    return None