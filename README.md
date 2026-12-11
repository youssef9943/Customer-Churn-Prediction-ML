# Customer Churn Prediction Using Machine Learning

## Project Overview
This project uses Machine Learning classification algorithms to predict whether a customer will leave a service (Churn) or continue using it (Stay).

The goal is to analyze customer data and identify patterns that may indicate customer churn.

## Machine Learning Models
Three classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Data Preprocessing
- Categorical Feature Encoding using Pandas.
- Feature Scaling using StandardScaler.
- Handling Imbalanced Data using `class_weight="balanced"`.
- Train-Test Split with Stratification.

## Model Evaluation
Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- 5-Fold Cross Validation

## Data Visualization
- Feature Importance Plot.
- Confusion Matrix.
- ROC Curve Comparison.
- Model Performance Comparison.

## New Customer Prediction
The project allows users to enter new customer information and predicts:

- Whether the customer will Stay or Churn.
- Customer Churn Probability.
- The Best Performing Model.

## Technologies & Libraries
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/youssef9943/Customer-Churn-Prediction-ML.git
```

2. Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

3. Make sure `customer_churn.csv` is in the project directory.

4. Run the project:

```bash
python main.py
```

## Author
Youssef Ayman

GitHub: https://github.com/youssef9943
