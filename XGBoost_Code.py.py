# 📌 Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc,
    confusion_matrix, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# 📌 Load and prepare data
df = pd.read_csv("Chronic_Kidney_Dsease_data.csv")

# Drop irrelevant columns if present
for col in ["PatientID", "DoctorInCharge"]:
    if col in df.columns:
        df = df.drop(columns=col)

# Split features and target
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# 📌 Define models
base_learners = [
    ('rf', RandomForestClassifier(random_state=42)),
    ('svm', SVC(probability=True, random_state=42)),
    ('ann', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42))
]

meta_learner = LogisticRegression()
stacking_model = StackingClassifier(estimators=base_learners, final_estimator=meta_learner)
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

# 📌 Train models
stacking_model.fit(X_train_smote, y_train_smote)
xgb_model.fit(X_train_smote, y_train_smote)

# 📌 Predictions
y_pred_stack = stacking_model.predict(X_test)
y_prob_stack = stacking_model.predict_proba(X_test)[:, 1]

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

# 📌 Evaluation Metrics
roc_auc_stack = roc_auc_score(y_test, y_prob_stack)
roc_auc_xgb = roc_auc_score(y_test, y_prob_xgb)

print("----- Stacking Model Performance -----")
print(f"Accuracy     : {accuracy_score(y_test, y_pred_stack):.4f}")
print(f"Precision    : {precision_score(y_test, y_pred_stack):.4f}")
print(f"Recall       : {recall_score(y_test, y_pred_stack):.4f}")
print(f"F1 Score     : {f1_score(y_test, y_pred_stack):.4f}")
print(f"ROC-AUC      : {roc_auc_stack:.4f}")

print("\n----- XGBoost Model Performance -----")
print(f"Accuracy     : {accuracy_score(y_test, y_pred_xgb):.4f}")
print(f"Precision    : {precision_score(y_test, y_pred_xgb):.4f}")
print(f"Recall       : {recall_score(y_test, y_pred_xgb):.4f}")
print(f"F1 Score     : {f1_score(y_test, y_pred_xgb):.4f}")
print(f"ROC-AUC      : {roc_auc_xgb:.4f}")

# 📌 Confusion Matrices
cm_stack = confusion_matrix(y_test, y_pred_stack)
print("\nConfusion Matrix - Stacking Model:")
print(cm_stack)

disp_stack = ConfusionMatrixDisplay(confusion_matrix=cm_stack, display_labels=["CKD", "NOT_CKD"])
disp_stack.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix - Stacking Model")
plt.tight_layout()
plt.savefig("confusion_matrix_stacking.png")
plt.show()

cm_xgb = confusion_matrix(y_test, y_pred_xgb)
print("\nConfusion Matrix - XGBoost Model:")
print(cm_xgb)

disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_xgb, display_labels=["CKD", "NOT_CKD"])
disp_xgb.plot(cmap=plt.cm.Greens)
plt.title("Confusion Matrix - XGBoost Model")
plt.tight_layout()
plt.savefig("confusion_matrix_xgboost.png")
plt.show()

# 📌 ROC Curve
fpr_stack, tpr_stack, _ = roc_curve(y_test, y_prob_stack)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)

plt.figure(figsize=(10, 6))
plt.plot(fpr_stack, tpr_stack, label=f"Stacking (AUC = {roc_auc_stack:.2f})", color="blue")
plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC = {roc_auc_xgb:.2f})", color="green")
plt.plot([0, 1], [0, 1], linestyle='--', color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_comparison.png")
plt.show()

# 📌 SHAP Summary Plot
explainer = shap.Explainer(xgb_model, X_train_smote)
shap_values = explainer(X_test)

shap.summary_plot(shap_values, X_test, show=True)
plt.tight_layout()
plt.savefig("shap_summary.png")
