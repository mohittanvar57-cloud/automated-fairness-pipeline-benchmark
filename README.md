# The Illusion of Blindness: Why Hiding Gender Doesn't Make AI Fair—and How to Fix It in Under a Second

**Author:** Mohit Kumar (Independent Researcher)  
[![Download Full Paper](https://img.shields.io/badge/📄_Download_Full_Paper-PDF-red?style=for-the-badge)](./The_Illusion_of_Blindness_Bias_Mitigation.pdf)
[![Open In Colab](https://img.shields.io/badge/Open_In_Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)]([https://colab.research.google.com/github/mohittanvar57/automated-fairness-pipeline-benchmark/blob/main/Bias_Mitigation_Benchmark.ipynb](https://github.com/mohittanvar57-cloud/automated-fairness-pipeline-benchmark/blob/main/Bias_Mitigation_Benchmark.ipynb))

## Overview
Many automated hiring and loan-screening pipelines attempt to prevent discrimination by simply deleting sensitive columns like `sex` or `race` before training ("fairness through unawareness"). This repository benchmarks a four-stage automated fairness pipeline across **Logistic Regression**, **Random Forest**, and **XGBoost** on the **UCI Adult Income dataset ($N = 48,842$)** using Python, `scikit-learn`, and `Fairlearn`.

### Key Findings
* **Hiding Gender Fails:** Even without `sex` or `race` in the training features, all baseline models score a **Disparate Impact Ratio around `0.30`** (well below the `0.80` EEOC legal benchmark) due to correlated proxy features.
* **Post-Processing Wins on Speed & Parity:** Applying group-specific threshold optimization (`ThresholdOptimizer`) on **XGBoost** restores Disparate Impact to **`0.9791`** with **`84.96%` accuracy** in just **`0.44 seconds`**—over **65x faster** than in-processing (`28.97s`).
* **Metric Trade-Off:** Enforcing Demographic Parity increases Equalized Odds Difference across all models, demonstrating that fairness constraints must be chosen carefully.

---

## Results Visualization
![Accuracy vs Fairness Trade-Off](./fairness_tradeoff_charts.png)

---

## Full Benchmark Results (UCI Adult Dataset)

| Model | Mitigation Stage | Accuracy | F1-Score | DP Difference (↓) | EO Difference (↓) | Disparate Impact (↑) | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0. Baseline | 0.8535 | 0.6605 | 0.1677 | 0.0708 | 0.3241 | 2.77 |
| Logistic Regression | 1. Pre-Processing | 0.8450 | 0.6289 | 0.0852 | 0.1405 | 0.5877 | 4.77 |
| Logistic Regression | 2. In-Processing | 0.8322 | 0.5766 | 0.0039 | 0.2840 | 0.9755 | 45.35 |
| Logistic Regression | 3. Post-Processing | 0.8292 | 0.5713 | 0.0107 | 0.3286 | 0.9357 | 0.53 |
| Random Forest | 0. Baseline | 0.8629 | 0.6618 | 0.1537 | 0.0828 | 0.2924 | 3.48 |
| Random Forest | 1. Pre-Processing | 0.8628 | 0.6648 | 0.1509 | 0.0564 | 0.3148 | 7.80 |
| Random Forest | 2. In-Processing | 0.8449 | 0.5918 | 0.0088 | 0.2800 | 0.9389 | 97.21 |
| Random Forest | 3. Post-Processing | 0.8426 | 0.6064 | 0.0070 | 0.3310 | 0.9576 | 0.78 |
| XGBoost | 0. Baseline | **0.8736** | **0.7043** | 0.1683 | 0.0790 | 0.3114 | 0.94 |
| XGBoost | 1. Pre-Processing | 0.8727 | 0.7031 | 0.1708 | 0.0932 | 0.3074 | 1.32 |
| XGBoost | 2. In-Processing | 0.8516 | 0.6249 | 0.0068 | 0.2735 | 0.9572 | 28.97 |
| **XGBoost** | **3. Post-Processing** | **0.8496** | **0.6274** | **0.0035** | **0.3276** | **0.9791** | **0.44** |

---

## How to Reproduce
1. Open `Bias_Mitigation_Benchmark.ipynb` in Google Colab.
2. Install dependencies:
   ```bash
   pip install fairlearn xgboost scikit-learn pandas matplotlib seaborn
