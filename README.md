# Credit Card Fraud Detection

An end-to-end machine learning project that detects fraudulent credit card transactions, from data preprocessing and model comparison through to a deployed REST API with experiment tracking and monitoring.

## Problem

Fraud is rare: only **492 of 284,807 transactions (0.17%)** in this dataset are fraudulent. That imbalance makes accuracy useless as a metric. A model that labels every transaction "genuine" scores 99.83% accuracy while catching zero fraud. This project focuses on **recall** (how much fraud is caught), **precision** (how many fraud alerts are real) and **PR-AUC**.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) on Kaggle: transactions made by European cardholders over two days in September 2013.

- `Time`: seconds since the first transaction
- `V1`–`V28`: anonymised features (PCA-transformed for confidentiality)
- `Amount`: transaction amount
- `Class`: target (0 = genuine, 1 = fraud)

The CSV (~150 MB) is not included in this repo because it exceeds GitHub's file size limit. Download it from Kaggle and place it at `data/creditcard.csv`.

## Approach

1. **Stratified 80/20 train–test split** so both sets keep the 0.17% fraud ratio.
2. **StandardScaler** fitted on the training set only, to avoid data leakage.
3. **SMOTE** applied to the training set only, creating synthetic fraud examples so the model learns the minority class. The test set stays real and imbalanced, so results reflect real-world conditions.
4. **Model comparison**: Logistic Regression, Decision Tree and Random Forest (200 trees).
5. **Deployment**: the best model is served through a Flask API, with MLflow tracking and Prometheus monitoring.

## Results

Evaluated on the untouched test set (56,962 transactions, 98 of them fraud):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9741 | 0.0578 | 0.9184 | 0.1088 | 0.9708 | 0.7245 |
| Decision Tree | 0.9976 | 0.3949 | 0.7857 | 0.5256 | 0.8918 | 0.3106 |
| **Random Forest** | **0.9995** | **0.8901** | **0.8265** | **0.8571** | **0.9754** | **0.8721** |

**Random Forest is the best model.** It catches about 83% of fraud cases, and roughly 9 out of 10 of its fraud alerts are real. Logistic Regression catches slightly more fraud (92%) but raises so many false alarms (precision under 6%) that it would be unusable in practice. A single Decision Tree overfits; averaging 200 trees reduces that variance.

## Project structure

```
credit-card-fraud-detection/
├── src/
│   ├── model_comparison.py   # compares the three models on all metrics
│   └── train_and_serve.py    # trains the final model and serves it via Flask
├── data/                     # put creditcard.csv here (not tracked by git)
├── models/                   # saved model + scaler (created on first run, not tracked)
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python src/model_comparison.py   # compare models
python src/train_and_serve.py    # train (first run) and start the API
```

Training takes several minutes on the first run. After that the saved model loads instantly. Use `--retrain` to force a new training run.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service status and whether the model is loaded |
| `/predict` | POST | Takes one transaction as JSON and returns the prediction and fraud probability |

Example request body (all 30 features required):

```json
{"Time": 0, "V1": -1.36, "V2": -0.07, "...": "...", "V28": -0.02, "Amount": 149.62}
```

Example response:

```json
{"prediction": 0, "fraud_probability": 0.01}
```

## Monitoring and tracking

- **MLflow** records parameters and metrics for every training run. View them with `mlflow ui` and open http://localhost:5000 (stop the API first, or run `mlflow ui --port 5001`).
- **Prometheus** metrics (request counts by status, prediction latency) are exposed at http://localhost:8000/metrics.
- Each trained model and scaler is saved with a timestamp, so earlier versions can be restored.

## Future improvements

- SHAP explanations for individual predictions
- Tuning the decision threshold to trade precision against recall
- XGBoost and Isolation Forest comparisons
- Docker packaging and cloud deployment

## Author

**Srinidhi Adavelly** · [LinkedIn](https://www.linkedin.com/in/srinidhiadavelly)
