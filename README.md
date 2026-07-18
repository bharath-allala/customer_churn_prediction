# Customer Churn Prediction Pipeline

End-to-end machine learning pipeline that predicts customer churn from bank
customer records: cleaning, feature engineering, model training/comparison,
evaluation, and a saved deployable model.

## Repo structure

```
.
├── data/
│   └── CustomerChurnRecords.csv    # source dataset (10,000 rows, 18 columns)
├── notebooks/
│   └── churn_pipeline.ipynb        # interactive, cell-by-cell walkthrough
├── src/
│   └── churn_pipeline.py           # same pipeline as a standalone script
├── artifacts/
│   ├── metadata.json               # chosen model + feature list + test score
│   ├── feature_importance.csv
│   ├── results_realistic.csv       # model comparison (deployable version)
│   └── results_with_complain.csv   # model comparison (shows leakage effect)
├── requirements.txt
└── README.md
```

Note: the trained `churn_model_pipeline.joblib` file is **not** committed
(see `.gitignore`) — regenerate it locally by running the pipeline, since
committing binary model files bloats repo size and diffs. Remove the
`*.joblib` line from `.gitignore` if you'd rather version it directly, or
use [Git LFS](https://git-lfs.com/) for larger models.

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Notebook** (recommended for exploring):
```bash
jupyter notebook notebooks/churn_pipeline.ipynb
```

**Script** (for CI/automation):
```bash
python src/churn_pipeline.py
```

Both read `data/CustomerChurnRecords.csv` and write results to `artifacts/`.

## What the pipeline does

1. Drops non-predictive identifier columns (`RowNumber`, `CustomerId`, `Surname`)
2. Engineers 5 features: balance-to-salary ratio, zero-balance flag, age
   group, tenure-by-age, products-per-tenure
3. Builds a `ColumnTransformer` (scaling + one-hot encoding) wrapped in a
   scikit-learn `Pipeline`, so preprocessing is fit only on training data
4. Trains and 5-fold cross-validates Logistic Regression, Random Forest, and
   Gradient Boosting
5. Evaluates on a held-out 20% test set (accuracy, precision, recall, F1, ROC-AUC)
6. Saves the best-performing pipeline as a single deployable artifact

## Important: `Complain` is a leakage column

`Complain` is ~99.8% identical to the target `Exited` — a complaint is
typically logged around the same time as the churn event, so it isn't
available as a genuine *predictive* signal ahead of time. The pipeline runs
both versions for comparison, but only the leakage-free model
(`results_realistic.csv`) is the one meant for deployment.

| Version | Best model | Test ROC-AUC |
|---|---|---|
| With `Complain` | Random Forest | 0.9996 (inflated — leakage) |
| Without `Complain` | Gradient Boosting | ~0.88 (realistic) |

## License

Add a license of your choice (e.g. MIT) before making this repo public.
