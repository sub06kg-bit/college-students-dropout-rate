# Predicting Student Dropout Risk Using Multiclass Machine Learning Models

---

## 📐 Repository Architecture

student-dropout-risk-ml/
│
├── data/
│ ├── student_dropout_dataset.csv # Kaggle (primary)
│ ├── student-mat.csv # UCI benchmark
│ └── README_DATA.md # Dataset documentation
│
├── src/
│ ├── data_loader.py
│ ├── preprocessing.py
│ ├── train_models.py
│ ├── evaluate_models.py
│ └── visualize_results.py
│
├── results/
│ ├── final_results.md
│ ├── metrics_summary.csv
│ └── experimental_logs.txt
│
├── figures/
│ ├── confusion_matrix.png
│ ├── roc_curves.png
│ └── feature_importance.png
│
├── config.py
├── requirements.txt
├── README.md
├── CITATION.cff
├── LICENSE
├── .gitignore
└── environment.yml

yaml
Copy code

---

## 📌 Overview

This repository accompanies the academic research paper:

**_Predicting Student Dropout Risk Using Multiclass Machine Learning Models_**

The study proposes a **multiclass student dropout risk prediction framework**
categorizing students into:

- **Low Risk**
- **Medium Risk**
- **High Risk**

### Feature Domains Used
- Academic performance
- Attendance records
- Socio-economic indicators
- Demographic attributes

### Machine Learning Models Evaluated
- **Logistic Regression** (baseline)
- **Decision Tree** (interpretability-focused)
- **XGBoost** (high-performance ensemble)

The project emphasizes **interpretability, reproducibility, and educational policy relevance**.

---

## 👨‍🔬 Authors & Research Roles

**Subham Das**  
Department of CSE (AI & ML), Asansol Engineering College  
📧 **sub06kg@gmail.com**

### Research Roles
- Principal Investigator  
- Project Director  
- Research Associate  
- Statistician / Data Analyst  
- Research Assistant  
- Subject Matter Expert (Education Policy)

---

## 📂 Dataset

### Primary Dataset
**Kaggle (2025): Predict Students’ Dropout and Academic Success**  
🔗 https://www.kaggle.com/datasets/adilshamim8/predict-students-dropout-and-academic-success

### Secondary Dataset
**UCI Machine Learning Repository: Student Performance Dataset**

📌 **Note:**  
All dataset files are preserved **unchanged** to ensure **academic integrity and reproducibility**.

---

## ⚙️ Methodology

### 1. Preprocessing
- Missing value imputation
- One-hot encoding of categorical features
- Feature scaling (Logistic Regression)
- Multiclass label generation (Low / Medium / High risk)

### 2. Models
| Model | Purpose |
|------|--------|
| Logistic Regression | Baseline comparison |
| Decision Tree | Rule-based interpretability |
| XGBoost | High-performance ensemble |

### 3. Evaluation Metrics
- Accuracy
- Precision / Recall / F1-score (Macro)
- ROC-AUC (One-vs-Rest)
- Confusion Matrix
- Feature Importance Analysis

---

## 📊 Outputs

### Generated Visualizations
- `confusion_matrix.png`
- `roc_curves.png`
- `feature_importance.png`

### Experimental Artifacts
- `results/metrics_summary.csv`
- `results/experimental_logs.txt`
- `results/final_results.md`

---

## ▶️ How to Run

```bash
git clone https://github.com/your-username/student-dropout-risk-ml.git
cd student-dropout-risk-ml
pip install -r requirements.txt
python src/train_models.py
python src/evaluate_models.py
🧪 Reproducibility
Fixed random seeds

Version-locked dependencies

Deterministic train-test splits

Logged metrics and figures

IEEE-compatible experimental documentation

📈 Key Findings
XGBoost achieves the highest ROC-AUC (> 0.85)

Socio-economic features significantly improve Medium/High risk separation

Attendance remains the strongest predictive factor

Multiclass modeling enables targeted institutional interventions

📚 References
Al-Barrak, O., & Al-Razgan, M. (2016).
Predicting student attrition using decision trees and neural networks.
International Journal of Advanced Computer Science and Applications.

Zhou, L., et al. (2020).
Student retention analysis integrating demographic features.
Computers & Education.

Kaggle (2025).
Predict Students Dropout and Academic Success Dataset.

📜 License
This project is released under the MIT License.
See LICENSE for details.

📖 Citation
For citing this work, please use the metadata provided in CITATION.cff.