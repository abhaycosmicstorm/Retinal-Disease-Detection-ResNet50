# Retinal Disease Detection Using Transfer Learning

### A Multi-Dataset Study of Diabetic Retinopathy and Glaucoma

## Overview

This project explores deep learning-based retinal disease detection using transfer learning with ResNet50. It investigates diabetic retinopathy (DR) and glaucoma across multiple publicly available retinal fundus image datasets.

A Streamlit-based research prototype integrates two independent prediction modules:

1. **Diabetic Retinopathy Detection:** Five-class severity classification using the APTOS 2019 dataset.
2. **Glaucoma Detection:** Binary classification using the ACRIMA dataset.

Additional experiments were conducted using RFMiD for diabetic retinopathy detection and Drishti-GS1 for external glaucoma evaluation.

> **Disclaimer:** This project is an academic research prototype. It is not a clinically validated medical diagnostic system and must not be used as a substitute for professional medical examination.

## Project Structure

```text
Retinal-Disease-Detection/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── best_acrima_resnet50.pth
│   └── best_resnet50_finetuned.pth
│
├── results/
│   └── project_results.csv
│
└── src/
    ├── ACRIMA/
    ├── APTOS/
    └── RFMiD/
```

## Datasets

### 1. APTOS 2019 – Diabetic Retinopathy

The APTOS 2019 dataset was used for five-class diabetic retinopathy severity classification.

- 3,662 labelled training images.
- Five severity categories:
  - 0 – No DR
  - 1 – Mild
  - 2 – Moderate
  - 3 – Severe
  - 4 – Proliferative DR
- Stratified 80:20 training-validation split.
- Training images: 2,929.
- Validation images: 733.

### 2. ACRIMA – Glaucoma Detection

The ACRIMA dataset was used for binary glaucoma classification.

- 705 retinal fundus images.
- 396 glaucoma images.
- 309 normal images.
- Stratified 70:15:15 training-validation-test split.
- Training: 493 images.
- Validation: 106 images.
- Testing: 106 images.

### 3. RFMiD – Additional DR Experiment

RFMiD was used for a separate multi-label classification experiment.

Three disease outputs were investigated:

- Diabetic Retinopathy (DR)
- Optic Disc Cupping (ODC)
- Media Haze (MH)

The experiment used 1,920 labelled training images and a stratified 80:20 training-validation split.

### 4. Drishti-GS1 – External Evaluation

Drishti-GS1 was used to evaluate the ACRIMA-trained glaucoma model on an external dataset.

- 51 test images.
- 38 glaucoma cases.
- 13 normal cases.
- No model retraining was performed on this external test set.

## Methodology

### Model Architecture

ResNet50 was selected as the primary deep learning architecture using transfer learning.

The experiments involved:

- ImageNet-pretrained ResNet50.
- Modification of the final fully connected layer.
- Dataset-specific classification heads.
- Fine-tuning where applicable.
- Cross-entropy loss for multi-class classification.
- Binary cross-entropy with logits for binary and multi-label classification.

### Image Preprocessing

The preprocessing pipeline included:

- RGB image conversion.
- Image resizing to 384 × 384 pixels.
- Dark-border cropping for APTOS images.
- ImageNet mean and standard deviation normalization.

### Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Sensitivity (Recall)
- Specificity
- F1-score
- ROC-AUC
- Quadratic Weighted Kappa (QWK), where applicable

## Experimental Results

### APTOS 2019 – Five-Class DR Classification

| Metric | Fine-tuned ResNet50 |
|---|---:|
| Validation Accuracy | 77.76% |
| Macro F1-score | 61.00% |
| Weighted F1-score | 78.00% |
| Quadratic Weighted Kappa | 0.8497 |

### RFMiD – DR Multi-label Experiment

| Metric | DR |
|---|---:|
| Accuracy | 83.33% |
| Precision | 57.41% |
| Sensitivity | 77.50% |
| Specificity | 84.87% |
| F1-score | 65.96% |
| ROC-AUC | 90.09% |

Additional outputs:

| Metric | ODC | MH |
|---|---:|---:|
| Accuracy | 75.00% | 90.62% |
| Precision | 31.71% | 64.47% |
| Sensitivity | 76.47% | 84.48% |
| Specificity | 74.77% | 91.72% |
| F1-score | 44.83% | 73.13% |
| ROC-AUC | 84.83% | 93.69% |

These are validation results, not official test-set results.

### ACRIMA – Glaucoma Classification

| Metric | Test Result |
|---|---:|
| Accuracy | 91.51% |
| Precision | 90.32% |
| Sensitivity | 94.92% |
| Specificity | 87.23% |
| F1-score | 92.56% |
| ROC-AUC | 98.63% |

### Drishti-GS1 – External Glaucoma Evaluation

| Metric | External Test Result |
|---|---:|
| Accuracy | 74.51% |
| Precision | 74.51% |
| Sensitivity | 100.00% |
| Specificity | 0.00% |
| F1-score | 85.39% |
| ROC-AUC | 70.65% |

The model predicted every image in the external test set as glaucoma at the default 0.5 threshold. Although the ROC-AUC indicates some ranking ability, the fixed-threshold classification results reveal poor generalization.

This highlights the importance of external validation and potential dataset domain shifts in medical image classification.

## Streamlit Application

The project includes a Streamlit application that provides two independent prediction modules:

- Diabetic Retinopathy Classification (APTOS).
- Glaucoma Classification (ACRIMA).

The application loads the trained model checkpoints and processes uploaded retinal fundus images to generate predictions.

### Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/Retinal-Disease-Detection.git
cd Retinal-Disease-Detection
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Launch the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- The datasets have different image characteristics and distributions.
- The experiments use image-level splits; patient-level separation could not be verified because patient identifiers were unavailable.
- APTOS results are based on a validation split.
- RFMiD results are based on validation data.
- The external Drishti-GS1 evaluation indicates a substantial generalization challenge.
- The datasets and their original annotations are not included in this repository.
- Training and evaluation scripts may require local dataset paths to be configured before execution.

Further research is needed to improve generalization, evaluate larger external datasets, and investigate more robust preprocessing and classification strategies.

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet50
- OpenCV
- NumPy
- Pillow
- Streamlit
- Scikit-learn

## Future Work

- Improve cross-dataset generalization.
- Investigate domain adaptation techniques.
- Explore explainable AI methods such as Grad-CAM.
- Evaluate performance on larger independent datasets.
- Investigate improved class imbalance handling.

## Acknowledgements

The project uses publicly available retinal fundus image datasets for academic research. The original dataset creators retain their respective rights and licensing terms.

## Author

**Abhay Raj**

GitHub: https://github.com/abhaycosmicstorm