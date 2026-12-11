import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
)

# Read Dataset
df = pd.read_csv('customer_churn.csv')

# Encode Categorical Feature (contract_type -> 0/1 columns)
df = pd.get_dummies(df, columns=["contract_type"], drop_first=True, dtype=int)

# Features and Target
features = [col for col in df.columns if col != "churn"]

x = df[features].values
y = df["churn"].values

# Split Data (stratify keeps the churn ratio equal in train and test)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=50, stratify=y
)

# Create Models (class_weight="balanced" handles the fact that only ~22% of customers churn)
# (Logistic Regression needs scaling, so it is wrapped in a pipeline)
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=50)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=50
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=50
    )
}

# Train and Evaluate Models
results = {}

for name, model in models.items():

    # Train Model
    model.fit(x_train, y_train)

    # Prediction
    pred = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1]

    # Evaluation
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)

    results[name] = {
        "model": model,
        "prediction": pred,
        "probability": prob,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "AUC": auc
    }

    print("\n", name)
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1:", f1)
    print("AUC:", auc)

# Cross Validation
print("\nCross Validation:")

for name, model in models.items():

    scores = cross_val_score(
        model,
        x_train,
        y_train,
        cv=5,
        scoring="f1"
    )

    print(name)
    print("CV Scores:", scores)
    print("Average F1:", scores.mean())

# Compare Models
comparison = pd.DataFrame({
    name: {
        "Accuracy": results[name]["Accuracy"],
        "Precision": results[name]["Precision"],
        "Recall": results[name]["Recall"],
        "F1": results[name]["F1"],
        "AUC": results[name]["AUC"]
    }
    for name in results
})

print("\nModel Comparison:")
print(comparison)

# Select Best Model Based on Test F1
best_name = max(results, key=lambda name: results[name]["F1"])
best_model = results[best_name]["model"]
best_pred = results[best_name]["prediction"]

print("\nBest Model:", best_name)

# Feature Importance (from Random Forest)
forest_model = results["Random Forest"]["model"]

importance = forest_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance_df)

# Feature Importance Plot
plt.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance - Random Forest")
plt.xticks(rotation=30)
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# Confusion Matrix (Best Model)
cm = confusion_matrix(y_test, best_pred)
ConfusionMatrixDisplay(cm, display_labels=["Stay", "Churn"]).plot()
plt.title(f"Confusion Matrix - {best_name}")
plt.show()

# ROC Curve (All Models)
for name in results:
    fpr, tpr, _ = roc_curve(y_test, results[name]["probability"])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['AUC']:.3f})")

plt.plot([0, 1], [0, 1], color="red", linestyle="--", label="Random Guess")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.show()

# Compare Model Performance
comparison.T.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.show()

# New Prediction
print("\nEnter New Customer Information:")

tenure_months = int(input("Enter tenure (months): "))
monthly_charges = float(input("Enter monthly charges: "))
total_charges = float(input("Enter total charges: "))
support_calls = int(input("Enter support calls: "))
late_payments = int(input("Enter late payments: "))
num_services = int(input("Enter number of services: "))
autopay = int(input("Autopay? (1 = yes, 0 = no): "))
contract_type = input("Contract (Month-to-month / One year / Two year): ")

new_customer = pd.DataFrame([{
    "tenure_months": tenure_months,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "support_calls": support_calls,
    "late_payments": late_payments,
    "num_services": num_services,
    "autopay": autopay,
    "contract_type_One year": int(contract_type == "One year"),
    "contract_type_Two year": int(contract_type == "Two year")
}])[features]

prediction = best_model.predict(new_customer.values)[0]
probability = best_model.predict_proba(new_customer.values)[0][1]

print("\nPrediction:", "Churn" if prediction == 1 else "Stay")
print("Churn Probability:", round(probability * 100, 2), "%")
print("Used Model:", best_name)