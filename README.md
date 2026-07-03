# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using classification models trained on a highly imbalanced, real-world transaction dataset.

## Overview

Credit card fraud is a classic "needle in a haystack" problem — fraudulent transactions typically make up a tiny fraction of all transactions, which makes standard classification approaches struggle. This project explores that challenge end-to-end: from understanding the imbalance, to preprocessing, to training and evaluating models built to handle it.

## Dataset

The project uses the popular [Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud) (`creditcard.csv`), which contains transactions made by European cardholders in September 2013.

- **284,807** transactions
- **492** labeled as fraud (~0.17% of all transactions)
- **30 features**: `Time`, `Amount`, and 28 anonymized PCA components (`V1`–`V28`) derived from the original data for confidentiality
- **Target**: `Class` (1 = fraud, 0 = legitimate)

> Note: Due to size and licensing, `creditcard.csv` is not included in this repo. Download it from Kaggle and place it in the project root before running the notebook.

## Approach

1. **Exploratory Data Analysis**
   - Visualized the severe class imbalance (fraud vs. legitimate transactions)
   - Examined feature correlation with the fraud label to understand which variables carry the most signal

2. **Preprocessing**
   - Standardized features (`V1`–`V28`) using `StandardScaler`
   - Applied L1 normalization to the feature matrix
   - Split data into training (70%) and test (30%) sets

3. **Handling Class Imbalance**
   - Used `compute_sample_weight` to assign balanced weights during training, ensuring the rare fraud class isn't ignored by the model

4. **Modeling**
   - **Decision Tree Classifier** (max depth = 4, balanced sample weights)
   - **Linear SVM** (`LinearSVC`, balanced class weights, hinge loss)

5. **Evaluation**
   - Measured performance using **ROC-AUC**, a suitable metric for imbalanced classification since it evaluates ranking quality across all thresholds rather than raw accuracy

## Results

| Model | ROC-AUC |
|---|---|
| Decision Tree | 0.939 |

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- Matplotlib

## Getting Started

```bash
# Clone the repo
git clone <your-repo-url>
cd <your-repo-name>

# Install dependencies
pip install numpy pandas matplotlib scikit-learn

# Download creditcard.csv from Kaggle and place it in the project root
# Then run the notebook
jupyter notebook creditcard_frauddetection.ipynb
```

## Future Improvements

- Evaluate the SVM model with ROC-AUC / precision-recall metrics alongside the Decision Tree
- Add precision-recall curves and confusion matrices, which are often more informative than ROC-AUC on highly imbalanced datasets
- Experiment with resampling techniques (SMOTE, undersampling) as an alternative to sample weighting
- Try ensemble methods (Random Forest, XGBoost, LightGBM) for potentially stronger performance
- Perform hyperparameter tuning via cross-validation

## License

This project is open source and available under the [MIT License](LICENSE).
