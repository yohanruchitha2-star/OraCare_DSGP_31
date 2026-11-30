# OraCare — DSGP Group 31

OraCare is a pre-screening prototype for mouth photographs. A person uploads one photo. The system checks that the photo is usable, classifies it, and explains the result in everyday language. It is not a diagnosis and it is not a clinical tool.

**Team:** Yohan Ruchitha (20251194), Novanya Mendis (20240690), Ravindu Dilsara (20241665), Raihan Rizvie (20251286)  
**Supervisor:** Mr. Sanjula Samarasekara  
**Institute:** Informatics Institute of Technology, in collaboration with Robert Gordon University

---

## How this repo is split

Each member has one folder. Put your code, notebooks, and notes only in your own folder. Do not edit another member’s folder. That keeps commits from overwriting each other’s work.

| Folder | Owner | What it is |
| --- | --- | --- |
| `agent1_and_preprocessing` | Ravindu Dilsara | Photo check, and the explanation of the photo result |
| `agent2_and_eda` | Yohan Ruchitha | Image data and EDA, and the explanation of the stage result |
| `model_1` | Novanya Mendis | The photo classifier |
| `model_2` | Raihan Rizvie | The stage estimate, used only after a cancer result |

The files named `normalFile(delete later)` are placeholders so GitHub keeps the empty folders. Delete yours when you add real work.

---

## What the project does, in order

1. The user uploads one mouth photograph.
2. **Preprocessing** checks the photo. A photo that cannot be read, is too small, too blurry, too dark, too bright, or too flat is rejected. The user is asked to take another one.
3. If the check fails, **Agent 1** explains why, in plain language, through the Grok API.
4. If the photo passes, **Model 1** returns one class and a confidence percentage:
   - `cancer`
   - `opmd` (oral potentially malignant disorder)
   - `not_cancer`
5. **Agent 1** then explains that class and the confidence. The text must match the model output. It must not add a diagnosis.
6. Only a `cancer` result opens the intake form. `opmd` and `not_cancer` stop here.
7. The form asks for age, gender, and where in the mouth the lesion is. Lesion size in millimetres is optional.
8. **Model 2** estimates `Localized`, `Regional`, or `Distant`. If its confidence is below 0.50, it does not guess. It tells the person to see a clinician.
9. **Agent 2** explains that stage estimate, or explains why Model 2 abstained. The text is not a TNM stage and not a diagnosis.

---

## What each section does

### `agent1_and_preprocessing` — Ravindu Dilsara

This section sits in front of Model 1 and speaks for Model 1.

- Check that the uploaded file can be opened.
- Apply the photo-quality gate before classification: the image must be readable, both sides at least 100 pixels, not too blurry, brightness in range, and contrast high enough.
- If the photo fails, Agent 1 sends that failed check to the Grok API and returns a short reason the person can act on (retake the photo).
- If Model 1 returns a class, Agent 1 explains that class and the confidence percentage in everyday language.
- The explanation must follow the class. It must not call the result a diagnosis.

### `agent2_and_eda` — Yohan Ruchitha

This section covers the image data and the explanation of Model 2.

- Collect and describe the oral-photograph datasets used for Model 1.
- Run the exploratory data analysis: how many images, duplicates, class counts, and which images pass the quality gate.
- The suitable training pool is cancer, opmd, and not_cancer. opmd stays its own class. It is not merged into cancer or into not_cancer.
- Agent 2 runs only after Model 2.
- If Model 2 confidence is below 0.50, Agent 2 explains why there is no stage estimate and that the person should see a clinician.
- If Model 2 returns Localized, Regional, or Distant, Agent 2 explains that estimate. It must not call it a TNM stage or a diagnosis.

### `model_1` — Novanya Mendis

This section is the photograph classifier.

- Input: one mouth photograph that has already passed the quality check.
- Output: `cancer`, `opmd`, or `not_cancer`, plus a confidence percentage.
- It does not return a yes-or-no answer. A possibly premalignant lesion is not labelled healthy, and it is not labelled cancer.
- Cancer is the minority class, so the model is judged with per-class recall and macro-F1, with cancer recall first. Overall accuracy alone is not the success metric.
- A cancer result is the only result that opens the intake form for Model 2.

### `model_2` — Raihan Rizvie

This section estimates spread. It runs only after Model 1 has returned cancer.

- Input from the form: age, gender, anatomical subsite, and lesion size in millimetres when the person knows it. If size is missing, the model still runs.
- If age, gender, or subsite is missing, the model does not run. The form names the missing field and waits.
- Output, when confidence is 0.50 or above: `Localized`, `Regional`, or `Distant`, with a score for each.
- Output, when confidence is below 0.50: no estimate. The person is told the system cannot estimate a stage.
- This is not a TNM stage and not a Model 1 class. The source table is the filtered oral cavity and pharynx registry table.

---

## Working in your folder

1. Clone the repo and pull before you start.
2. Add files only inside your folder.
3. Do not commit mouth photographs or registry rows. Those stay out of this repository.
4. Do not commit API keys. Keep the Grok key in a local environment variable.
5. Write a short commit message that says what you changed, for example `add blur check to the quality gate`.
6. Push your branch and open a pull request when a piece is ready for the group to look at.

