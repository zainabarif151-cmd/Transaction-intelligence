# 💳 Transaction Intelligence
### Fraud Analytics & Experimental Machine Learning Risk Scoring

## 1. Project Overview

Transaction Intelligence is a machine learning-based fraud analytics dashboard designed to explore financial transactions, analyze fraud patterns, evaluate classification performance, and generate experimental fraud probability estimates.

The project combines Python, machine learning, data preprocessing, and interactive visualization through Streamlit.

## 2. Key Features

- Interactive transaction analytics dashboard
- Fraud vs. genuine transaction distribution
- Fraud rate analysis by transaction type
- Interactive transaction filtering
- Model evaluation and confusion matrix
- Classification report
- Experimental fraud probability prediction
- Probability distribution visualization

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Gradient Boosting Classifier
- Streamlit
- Plotly
- Joblib

## 4. Machine Learning Workflow

1. Dataset loading and inspection
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Feature engineering
5. Categorical encoding and numerical scaling
6. Model training
7. Model evaluation
8. Model serialization
9. Streamlit deployment

## 5. Model Performance

The Gradient Boosting model was evaluated using a separate test dataset.

| Metric | Result |
|---|---:|
| ROC-AUC | 0.4868 |
| Average Precision | 0.0158 |
| Fraud Recall | 0.00 |
| Fraud F1-Score | 0.00 |

The model currently demonstrates weak predictive performance and does not reliably identify fraudulent transactions.

## 6. Project Structure

```text
Transaction_Intelligence_Project/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── fintech_transactions.csv
│
├── models/
│   └── gb_fraud_model.joblib
│
├── notebooks/
│
├── README.md
└── requirements.txt
```

## 7. Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Transaction_Intelligence_Project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run dashboard/app.py
```

## 8. Important Limitations

- The model has weak test performance.
- Fraud recall is currently zero at the default classification threshold.
- Predicted probabilities are not calibrated.
- The dataset should be treated as a sample dataset, not verified production banking data.
- Predictions are intended for educational and portfolio demonstration only.

**This project must not be used for real-world financial decisions.**

## 9. Author

**Zainab Arif**

Mathematics Graduate | Machine Learning & Data Science Enthusiast

Areas of Interest:
- Machine Learning
- Financial Analytics
- Fraud Detection
- Artificial Intelligence
- Quantitative Research