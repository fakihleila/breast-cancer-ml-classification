# Breast Cancer Classification with Lasso Regression

This project explores the use of machine learning to distinguish benign from malignant breast masses using quantitative measurements of cell nuclei. The individual analysis implements Lasso regression, evaluates its performance with nested five-fold cross-validation, and compares it to random guessing.

**Key result:** 95.61% mean five-fold accuracy and 0.9952 ROC-AUC.

[Explore the complete, executed Jupyter notebook](breast_cancer_lasso.ipynb).

## Dataset

The [Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) contains **569 observations and 30 numerical features** extracted from digitized fine-needle aspirate images. There are 357 benign and 212 malignant samples. The features summarize nuclear size, texture, shape, and related measurements. The notebook uses the same dataset distributed with scikit-learn, so no separate download is required.

## Method

- Encode benign as 0 and malignant as 1.
- Use a Lasso (L1-regularized linear regression) estimator. Threshold continuous predictions at 0.5 to assign the binary diagnosis.
- Use five-fold stratified cross-validation (`random_state=42`) for evaluation. Select the regularization strength in an inner five-fold validation on each outer training set; fit feature scaling within training folds to avoid leakage.
- Compare held-out predictions with a stratified random-guess baseline.

## Results

Mean performance across the five outer folds:

| Metric | Lasso | Random guess |
|---|---:|---:|
| Accuracy | 0.9561 | 0.5764 |
| Precision (malignant) | 0.9944 | 0.4230 |
| Recall (malignant) | 0.8869 | 0.3767 |
| F1 | 0.9373 | 0.3985 |
| ROC-AUC | 0.9952 | 0.5358 |
| MAE (lower is better) | 0.1920 | 0.4236 |

The pooled confusion matrix contains 356 true negatives, 1 false positive, 188 true positives, and 24 false negatives. Lasso outperforms random guessing, although missed malignant cases remain a key limitation.

![Confusion matrix](confusion_matrix.png)

![Five-fold ROC curves](roc_curves.png)

![Metrics compared with random guessing](model_comparison.png)

![Standardized Lasso coefficient magnitudes](lasso_coefficients.png)

## Reproduce the analysis

1. Clone the repository and open a terminal in the project folder.
2. Create and activate a virtual environment (optional but recommended), then install the dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. Run `jupyter notebook breast_cancer_lasso.ipynb` and select **Run All**.

The notebook includes the code, computed metrics, and figures. The data are supplied by scikit-learn. The analysis was run with Python 3.12. Results may vary slightly with numerical-library versions.

## Limitations

The dataset is small, has correlated predictors, and does not include patient medical history or molecular markers. The evaluation is internal cross-validation on a single dataset; performance on an independent clinical population is not established. This project is for educational purposes and is not a clinical diagnostic tool.

## References

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5DW2B).
- Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Biomedical Image Processing and Biomedical Visualization*, 1905, 861–870. [DOI](https://doi.org/10.1117/12.148698).
