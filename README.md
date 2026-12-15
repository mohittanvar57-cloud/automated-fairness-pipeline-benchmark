# The Illusion of Blindness: Why Hiding Gender Doesn't Make AI Fair—and How to Fix It in Under a Second

**Author:** Mohit Kumar (Independent Researcher, Kurukshetra, India)

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.2524479-105B9E?style=for-the-badge&logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.2524479)
[![Download Full Paper](https://img.shields.io/badge/Download_Full_Paper-PDF-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://github.com/mohittanvar57-cloud/automated-fairness-pipeline-benchmark/blob/main/The_Illusion_of_Blindness_Bias_Mitigation.pdf)
[![Open In Colab](https://img.shields.io/badge/Open_in_Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/mohittanvar57-cloud/automated-fairness-pipeline-benchmark/blob/main/Bias_Mitigation_Benchmark.ipynb)

---

## Overview

Removing sensitive demographic attributes such as gender from training data—often termed **"fairness through unawareness"**—is widely assumed to prevent algorithmic discrimination. However, correlated proxy variables (such as marital status, occupation, and hours worked) allow machine learning models to reconstruct protected traits and perpetuate disparities.

This repository contains the reproducible code, raw experimental data, figures, and IEEE-formatted preprint evaluating a **four-stage automated bias mitigation pipeline** across **Logistic Regression**, **Random Forest**, and **XGBoost** on the UCI Adult Income dataset ($N = 48,842$) using `scikit-learn` and `Fairlearn`.

---

## Key Benchmark Findings

* **Fairness Through Unawareness Fails:** Simply dropping the gender column leaves all baseline classifiers severely biased, yielding Disparate Impact Ratios (DIR) near **0.30**—well below the **0.80** legal four-fifths threshold.
* **Post-Processing Solves Bias in Sub-Second Runtime:** Threshold optimization on XGBoost achieves a near-ideal **DIR of 0.9791** while retaining **84.96% accuracy** in just **0.44 seconds**—over **65x faster** than in-processing exponentiated gradient reduction (**28.97 seconds**).
* **Metric Trade-Offs Matter:** Optimizing strictly for Demographic Parity increases Equalized Odds Difference across classifiers, highlighting the need for multi-metric auditing before deployment.

---

## Pareto Frontier & Runtime Comparison

![Accuracy vs. Fairness Trade-Off and Computational Cost](fairness_tradeoff_charts.png)

---

## Summary Results Table

| Model | Mitigation Stage | Accuracy | F1-Score | DP Difference | EO Difference | Disparate Impact Ratio | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0. Baseline (Unaware) | 0.8535 | 0.6605 | 0.1677 | 0.0708 | 0.3241 | 2.77 |
| **Logistic Regression** | 1. Pre-Processing (Reweighing) | 0.8450 | 0.6889 | 0.0858 | 0.1405 | 0.5877 | 4.77 |
| **Logistic Regression** | 2. In-Processing (Exp. Gradient) | 0.8322 | 0.6425 | 0.0040 | 0.2588 | 0.9742 | 45.28 |
| **Logistic Regression** | 3. Post-Processing (Threshold Opt.) | 0.8292 | 0.5715 | 0.0107 | 0.3280 | 0.9357 | 0.35 |
| **Random Forest** | 0. Baseline (Unaware) | 0.8629 | 0.6618 | 0.1537 | 0.0828 | 0.2924 | 3.48 |
| **Random Forest** | 1. Pre-Processing (Reweighing) | 0.8628 | 0.6648 | 0.1509 | 0.0564 | 0.3148 | 7.80 |
| **Random Forest** | 2. In-Processing (Exp. Gradient) | 0.8449 | 0.5918 | 0.0088 | 0.2800 | 0.9389 | 97.21 |
| **Random Forest** | 3. Post-Processing (Threshold Opt.) | 0.8426 | 0.6064 | 0.0070 | 0.3310 | 0.9576 | 0.78 |
| **XGBoost** | 0. Baseline (Unaware) | 0.8736 | 0.7043 | 0.1683 | 0.0790 | 0.3114 | 0.94 |
| **XGBoost** | 1. Pre-Processing (Reweighing) | 0.8727 | 0.7031 | 0.1708 | 0.0932 | 0.3074 | 1.32 |
| **XGBoost** | 2. In-Processing (Exp. Gradient) | 0.8516 | 0.6249 | 0.0068 | 0.2735 | 0.9572 | 28.97 |
| **XGBoost** | 3. Post-Processing (Threshold Opt.) | **0.8496** | **0.6274** | **0.0035** | **0.3276** | **0.9791** | **0.44** |

---

## Quick Engineering Guide

| Approach | Passes 0.80 Rule? | Verdict |
| :--- | :--- | :--- |
| Dropping Columns | No (~0.31) | Fails due to proxy features. |
| Pre-Processing | No (<= 0.59) | Too weak for tree models. |
| In-Processing | Yes (>= 0.94) | Accurate, but slow (29–97 s). |
| **Post-Processing** | **Yes (>= 0.94)** | **Best choice: < 1 s runtime.** |

---

## Repository Structure

```text
├── Bias_Mitigation_Benchmark.ipynb                 # End-to-end reproducible Python benchmark
├── The_Illusion_of_Blindness_Bias_Mitigation.pdf   # Full IEEE-formatted research preprint
├── adult_fairness_results.csv                      # Raw experimental metrics and runtimes
├── fairness_tradeoff_charts.png                    # High-resolution (300 DPI) Pareto & runtime figure
└── README.md                                       # Project documentation
