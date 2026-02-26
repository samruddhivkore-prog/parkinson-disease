# Parkinson's Disease Detection using Machine Learning

A clinical machine learning project to detect Parkinson's disease from biomedical voice measurements, with a focus on handling class imbalance and rigorous multi-algorithm evaluation.

## Overview

Parkinson's disease is a progressive neurological disorder. Early and accurate detection is critical for timely treatment. This project builds a robust classification model using voice measurement data, comparing multiple ML algorithms and resampling techniques to find the most reliable combination for clinical use.

## Dataset

- **Source:** UCI Machine Learning Repository — Parkinson's Disease Dataset
- **Features:** 22 biomedical voice measurements including:
  - Frequency features: `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)`
  - Jitter features: `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP`
  - Shimmer features: `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`
  - Noise ratios: `NHR`, `HNR`
  - Nonlinear features: `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE`
- **Target:** `status` — 1 = Parkinson's, 0 = Healthy
- **Class imbalance:** Dataset is imbalanced, requiring resampling before training


## Problem

The dataset is significantly imbalanced — far more Parkinson's samples than healthy samples. Training directly on imbalanced data causes models to be biased toward the majority class, reducing clinical reliability. This project systematically tests 7 resampling strategies to address this.


## Approach

### 1. Exploratory Data Analysis
- Distribution plots (histogram, KDE, distplot) for all 22 features
- Box plots to identify outliers
- Pair plots to visualise inter-feature relationships
- Class balance check on target variable

### 2. Resampling Techniques (7 strategies tested)
| Technique | Type |
|---|---|
| RandomUnderSampler | Under-sampling |
| TomekLinks | Under-sampling |
| RandomOverSampler | Over-sampling |
| ADASYN | Over-sampling |
| SMOTE | Over-sampling |
| SMOTEENN | Combined |
| SMOTETomek | Combined |

### 3. Classification Algorithms (6 models compared)
| Algorithm | Key Parameters |
|---|---|
| Logistic Regression | Default |
| Decision Tree | criterion=gini, max_depth=20 |
| Random Forest | n_estimators=100, max_depth=20 |
| Bagging Classifier | n_estimators=80, max_samples=0.6 |
| Support Vector Machine | kernel=linear |
| Gaussian Naive Bayes | Default |

### 4. Evaluation Metrics
- Accuracy Score
- Classification Report (Precision, Recall, F1-Score)
- ROC Curve and AUC Score
- Cross-validation


## Results

| Model | Resampling | Accuracy |
|---|---|---|
| **Random Forest** | **TomekLinks** | **97.43%** |
| Bagging Classifier | SMOTE | ~94% |
| Bagging Classifier | SMOTEENN | ~93% |

**Best combination:** Random Forest Classifier with TomekLinks under-sampling achieved the highest accuracy of **97.43%**, selected as the optimal model for clinical deployment.

## Key Findings

- TomekLinks (under-sampling) outperformed over-sampling techniques when paired with Random Forest, removing borderline ambiguous samples and improving decision boundary clarity
- Bagging Classifier was competitive but less consistent across resampling techniques
- Logistic Regression and Naive Bayes underperformed on this non-linear dataset
- ROC-AUC analysis confirmed Random Forest's superiority in distinguishing between classes


## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| ML | scikit-learn |
| Imbalanced Data | imbalanced-learn |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Notebook | Jupyter Notebook |

## Project Structure

```
parkinsons-disease-detection/
│
├── Parkinsons_Disease_Detection.ipynb   # Main notebook
├── Parkinsson_disease.csv               # Dataset
└── README.md                            # This file
```


## How to Run

```bash
# Clone the repo
git clone https://github.com/samruddhivkore-prog/parkinsons-disease-detection.git
cd parkinsons-disease-detection

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter

# Launch notebook
jupyter notebook Parkinsons_Disease_Detection.ipynb
```

## What I Learned

- How to handle class imbalance in clinical datasets using multiple resampling strategies
- Systematic multi-model, multi-technique comparison methodology
- ROC-AUC evaluation for medical classification problems where both precision and recall matter
- The importance of choosing the right evaluation metric in healthcare contexts — accuracy alone is not sufficient


## Author

**Samruddhi Kore**
MSc Artificial Intelligence, Dublin City University
[LinkedIn](https://www.linkedin.com/in/samruddhi-kore25082003/) | [GitHub](https://github.com/samruddhivkore-prog)
