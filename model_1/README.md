# Oral Cancer Detection Model

## Project Overview

This project is part of a second-year Data Science Group Project (DSGP) conducted at the Informatics Institute of Technology (IIT), affiliated with Robert Gordon University, UK.

The project investigates deep learning for preliminary oral image classification.

The current selected model is Fine-tuned EfficientNetB0 V3, developed using an improved group-aware dataset partitioning strategy.

## Classification Categories

- Cancer
- Not Cancer
- Oral Potentially Malignant Disorders (OPMD)

## Dataset

The original combined dataset contains 6,567 suitable oral images collected from four sources:

- Bangladesh dataset
- Kaggle dataset
- SMART-OM dataset
- University of Peradeniya (UOP) dataset

### Dataset Improvements in V3

- Recovered and verified UOP image-to-patient mappings.
- Excluded 12 images with unresolved patient mappings.
- Grouped 74 potential near-duplicate image pairs.
- Identified 18 strongly matching near-duplicate pairs.
- Applied group-aware dataset partitioning.
- Verified zero overlap between known patient groups across training, validation and testing partitions.

Patient-level independence outside the UOP dataset remains unverified.

### Final Dataset Distribution

| Class      | Images |
| ---------- | -----: |
| Cancer     |    889 |
| Not Cancer |   4329 |
| OPMD       |   1337 |
| Total      |   6555 |

The final class distribution used for training and evaluation is shown below.

### Dataset Split

| Class      | Training | Validation | Testing |
| ---------- | -------: | ---------: | ------: |
| Cancer     |      635 |        127 |     127 |
| Not Cancer |     3092 |        618 |     619 |
| OPMD       |      954 |        192 |     191 |
| Total      |     4681 |        937 |     937 |

| Split      | Images | Percentage |
| ---------- | -----: | ---------: |
| Training   |   4681 |     71.41% |
| Validation |    937 |     14.29% |
| Testing    |    937 |     14.29% |

All four V3 model configurations were trained and compared using the same group-aware dataset split.

## Model Development

Four model configurations were evaluated:

1. Basic Convolutional Neural Network (CNN)
2. EfficientNetB0 Baseline
3. Class-weighted EfficientNetB0
4. Fine-tuned EfficientNetB0

### Validation Performance

| Model                        | Accuracy | Cancer Recall | OPMD Recall | Macro F1 |
| ---------------------------- | -------: | ------------: | ----------: | -------: |
| CNN V3                       |   69.16% |        24.41% |      19.79% |   48.67% |
| EfficientNetB0 Baseline V3   |   78.98% |        65.35% |      51.04% |   72.15% |
| Weighted EfficientNetB0 V3   |   76.52% |        78.74% |      82.29% |   72.95% |
| Fine-tuned EfficientNetB0 V3 |   79.83% |        81.89% |      77.08% |   76.13% |

## Final Selected Model

Fine-tuned EfficientNetB0 V3 was selected because it achieved the highest validation accuracy, cancer recall and macro F1-score among the four V3 configurations.

Model selection was completed before evaluating the reserved V3 test partition.

### Model Configuration

- Architecture: EfficientNetB0
- Initial pretrained weights: ImageNet
- Input dimensions: 224 x 224 x 3
- Output classes: 3
- Optimizer: Adam
- Fine-tuning learning rate: 0.00001
- Batch size: 16
- Maximum fine-tuning epochs: 10
- Completed fine-tuning epochs: 8
- Best checkpoint: Epoch 5
- Early stopping patience: 3
- Loss: Sparse categorical cross-entropy
- Output activation: Softmax
- Class weighting: Enabled
- Fine-tuning: Last 30 backbone layers, excluding batch normalization layers
- Total parameters: 4,053,414
- Trainable parameters during fine-tuning: 1,487,203

## Final Model Performance

| Metric                              | Result |
| ----------------------------------- | -----: |
| Training Accuracy at Selected Epoch | 81.41% |
| Validation Accuracy                 | 79.83% |
| Test Accuracy                       | 79.30% |
| Test Macro F1-score                 | 75.53% |
| Test Weighted F1-score              | 79.92% |
| Correct Test Predictions            |    743 |
| Incorrect Test Predictions          |    194 |

### Test Classification Report

| Class      | Precision | Recall | F1-score | Support |
| ---------- | --------: | -----: | -------: | ------: |
| Cancer     |    75.57% | 77.95% |   76.74% |     127 |
| Not Cancer |    89.82% | 81.26% |   85.33% |     619 |
| OPMD       |    57.32% | 73.82% |   64.53% |     191 |

### Test Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Cancer | Not Cancer | OPMD |
| ------------------ | -----: | ---------: | ---: |
| Cancer             |     99 |         19 |    9 |
| Not Cancer         |     20 |        503 |   96 |
| OPMD               |     12 |         38 |  141 |

### Performance by Dataset

| Dataset    | Test Images | Accuracy | Cancer Recall |
| ---------- | ----------: | -------: | ------------: |
| Bangladesh |          97 |   93.81% |       100.00% |
| Kaggle     |         121 |   85.95% |        77.78% |
| SMART-OM   |         343 |   93.59% |        33.33% |
| UOP        |         376 |   60.37% |        25.00% |

Dataset-specific cancer recall should be interpreted alongside the number of cancer images available in each source.

### Important Classification Errors

- 28 cancer images were incorrectly classified.
- 19 cancer images were classified as not_cancer.
- 38 OPMD images were classified as not_cancer.
- 25 incorrect predictions had maximum softmax scores of at least 90%.

These findings demonstrate that the model is not suitable for autonomous clinical decision-making.

## V2 and V3 Comparison

| Metric                  |          V2 |      V3 |
| ----------------------- | ----------: | ------: |
| Test Accuracy           |      80.12% |  79.30% |
| Cancer Recall           |      81.20% |  77.95% |
| OPMD Recall             |      82.09% |  73.82% |
| Macro F1-score          |      78.32% |  75.53% |
| Known Patient Overlap   |     Present |    Zero |
| Near-Duplicate Grouping | Not Applied | Applied |

V3 addresses identified patient leakage and potential near-duplicate leakage. Although its test scores are lower, its evaluation methodology is more defensible.

The versions use different dataset partitions, so their performance results are not directly comparable.

## Installation

### Development Environment

- Python: 3.13.2
- TensorFlow: 2.21.0
- Keras: 3.15.1
- Operating System: Windows
- Training and inference: CPU

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The trained V3 model must be obtained through an authorised sharing method and placed at:

```text
trained_models_finetuned_v3/best_model.keras
```

Restricted datasets, patient metadata and model checkpoints must only be shared where permission has been granted.

## Individual Image Prediction

```powershell
python predict.py "path/to/image.jpg"
```

## Running the API

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description          |
| ------ | -------- | -------------------- |
| GET    | /        | Service information  |
| GET    | /health  | Service health       |
| POST   | /predict | Image classification |
| GET    | /docs    | API documentation    |

### Prediction Request

- Method: POST
- Endpoint: /predict
- Content type: multipart/form-data
- Parameter: file
- Supported formats: JPEG and PNG
- Maximum file size: 10 MiB
- Maximum image dimensions: 20 million pixels
- API version: 3.0.0

### Example Response

The following values are illustrative model scores.

```json
{
  "status": "success",
  "predicted_class": "cancer",
  "confidence": 0.85,
  "probabilities": {
    "cancer": 0.85,
    "not_cancer": 0.05,
    "opmd": 0.1
  },
  "model": "Fine-tuned EfficientNetB0 V3",
  "disclaimer": "For supervised research demonstration only. This output is not a medical diagnosis. Model scores are not clinical probabilities. A not_cancer prediction does not rule out cancer."
}
```

### API Error Responses

| Status Code | Description                       |
| ----------- | --------------------------------- |
| 400         | Empty, invalid or corrupted image |
| 413         | Image exceeds file size limit     |
| 415         | Unsupported image format          |
| 500         | Internal prediction error         |

### API Verification

The following local integration tests were completed successfully:

- Server startup
- Model loading
- Health endpoint
- Swagger documentation
- Live image prediction
- Corrupted image rejection
- Unsupported file format rejection

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- OpenCV
- Pillow
- FastAPI
- Uvicorn

## Limitations

- The model is intended for supervised academic research demonstrations only.
- The model has not been clinically validated.
- Cancer and OPMD misclassification remains possible.
- Performance varies substantially across dataset sources.
- Patient-level independence outside UOP remains unverified.
- Near-duplicate detection may not identify every related image.
- Prepared images may contain aspect-ratio distortion.
- Softmax confidence scores are not calibrated clinical probabilities.
- Photo eligibility checking must be performed before classification.
- API file validation does not establish clinical image suitability.
- The V3 test partition was reserved from V3 training, but its images were previously available during V2 development.
- External clinical validation is required.

## Data Privacy and Ethics

Restricted dataset images, patient information, patient mappings and individual image predictions must not be publicly redistributed.

Dataset usage conditions and original authors' attribution requirements must be respected.

Model checkpoint sharing must comply with applicable dataset agreements and institutional requirements.

## Disclaimer

This system is an oral image classification research prototype intended for supervised academic demonstrations. It must not be used as a substitute for professional medical examination, clinical diagnosis or treatment.
