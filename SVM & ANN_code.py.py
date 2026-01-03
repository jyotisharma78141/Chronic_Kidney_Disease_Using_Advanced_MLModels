import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

import shap
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# Load Dataset
df = pd.read_csv("kidney_disease.csv")
df.drop(columns=['id'], inplace=True)
df = df.applymap(lambda x: x.strip().lower() if isinstance(x, str) else x)
df['classification'] = df['classification'].replace({'ckd\t': 'ckd'})
df['classification'] = df['classification'].map({'ckd': 1, 'notckd': 0})

# Handle Missing Data
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
categorical_cols = df.select_dtypes(include='object').columns.tolist()

num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')
df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Drop highly correlated and leakage-prone features
drop_features = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
df.drop(columns=[col for col in drop_features if col in df.columns], inplace=True)

X = df.drop('classification', axis=1)
y = df['classification']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# ------------------- SVM -------------------
svm_model = SVC(kernel='rbf', probability=True, random_state=42, C=0.5, gamma='auto')
svm_model.fit(X_train, y_train)
svm_preds = svm_model.predict(X_test)
svm_probs = svm_model.predict_proba(X_test)[:, 1]

# ------------------- ANN -------------------
ann_model = Sequential([
    Dense(8, input_dim=X_train.shape[1], activation='relu'),
    Dropout(0.2),
    Dense(4, activation='relu'),
    Dropout(0.1),
    Dense(1, activation='sigmoid')
])
ann_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
ann_model.fit(X_train, y_train, validation_split=0.2, epochs=100, batch_size=16, callbacks=[early_stop], verbose=0)
ann_probs = ann_model.predict(X_test).flatten()
ann_preds = (ann_probs > 0.5).astype(int)

# ------------------- Evaluation -------------------
def evaluate_model(name, y_true, y_pred, y_prob):
    return {
        'Model': name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1 Score': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_prob)
    }

svm_results = evaluate_model("SVM", y_test, svm_preds, svm_probs)
ann_results = evaluate_model("ANN", y_test, ann_preds, ann_probs)
results_df = pd.DataFrame([svm_results, ann_results])
print("\nModel Comparison:\n", results_df.round(4))

# ------------------- Plots -------------------
# Confusion Matrix
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(confusion_matrix(y_test, svm_preds), annot=True, fmt='d', ax=ax[0], cmap='Blues')
ax[0].set_title("SVM Confusion Matrix")
sns.heatmap(confusion_matrix(y_test, ann_preds), annot=True, fmt='d', ax=ax[1], cmap='Greens')
ax[1].set_title("ANN Confusion Matrix")
plt.tight_layout()
plt.show()

# ROC Curves
svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_probs)
ann_fpr, ann_tpr, _ = roc_curve(y_test, ann_probs)
plt.figure(figsize=(8,6))
plt.plot(svm_fpr, svm_tpr, label='SVM')
plt.plot(ann_fpr, ann_tpr, label='ANN')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# ------------------- SHAP -------------------
kernel_explainer = shap.KernelExplainer(svm_model.predict_proba, X_train)
shap_values = kernel_explainer.shap_values(X_test[:50])
shap.summary_plot(shap_values[1], features=X_test[:50], feature_names=X.columns, show=True)