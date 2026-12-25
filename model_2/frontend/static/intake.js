// intake.js - checks the form, calls POST /predict-stage, shows the result.
const $ = (id) => document.getElementById(id);                 // short helper

// The form stays closed until Model 1 returns "cancer". The photo flow should call unlockIntakeForm().
function unlockIntakeForm() {
  $("fields").disabled = false;                                // open the inputs
  $("locked-msg").hidden = true;                               // hide the "locked" banner
}
window.unlockIntakeForm = unlockIntakeForm;
if (new URLSearchParams(location.search).get("dev") === "1") unlockIntakeForm();   // ?dev=1 opens it for testing

// Fill the subsite dropdown from the backend.
fetch("/subsites").then((r) => r.json()).then((d) => {
  $("subsite").innerHTML = '<option value="">Choose...</option>' +
    d.subsites.map((s) => `<option>${s}</option>`).join("");
}).catch(() => { $("subsite").innerHTML = '<option value="">Could not load</option>'; });

// Required fields: name the first missing one and wait.
function missingField() {
  if ($("age").value === "") return "age";
  if ($("gender").value === "") return "gender";
  if ($("subsite").value === "") return "lesion location";
  return null;
}

$("intake-form").addEventListener("submit", async (e) => {
  e.preventDefault();                                          // stay on the page
  $("error").textContent = "";
  const missing = missingField();
  if (missing) { $("error").textContent = `Please fill in: ${missing}.`; return; }

  const body = {
    age: Number($("age").value),
    gender: $("gender").value,
    subsite: $("subsite").value,
    lesion_size_mm: $("size").value === "" ? null : Number($("size").value),   // blank = unknown
  };
  $("go").disabled = true; $("go").textContent = "Working...";
  try {
    const r = await fetch("/predict-stage", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) { $("error").textContent = describeError(data); return; }
    show(data);
  } catch (err) {
    $("error").textContent = "Something went wrong. Please try again.";
  } finally {
    $("go").disabled = false; $("go").textContent = "Get estimate";
  }
});

function describeError(data) {                                 // FastAPI sends a string or a list of problems
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail)) return data.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ");
  return "The request could not be processed.";
}

function show(d) {
  $("result").hidden = false;
  $("r-title").textContent = d.abstained ? "No estimate" : `Estimated stage: ${d.stage_estimate}`;
  $("r-scores").innerHTML = d.abstained ? "" : Object.entries(d.scores).map(([k, v]) =>
    `<div class="bar"><span>${k}</span><div><i style="width:${Math.round(v * 100)}%"></i></div><b>${Math.round(v * 100)}%</b></div>`).join("");
  $("r-message").textContent = d.message || "";
  $("r-shap").hidden = !d.shap;                                // shown only when the backend returns SHAP values
  if (d.shap) $("r-shap-body").textContent = JSON.stringify(d.shap, null, 2);
  $("r-expl").hidden = !d.explanation;                         // shown only when Agent 2 returns text
  if (d.explanation) $("r-expl-body").textContent = d.explanation;
  $("r-note").textContent = d.note + " (" + d.model_version + ")";
  $("result").scrollIntoView({ behavior: "smooth" });
}