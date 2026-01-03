# train_lgbm_ckd.py
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay)
import joblib
import lightgbm as lgb

# ---------- Paths ----------
DATA_PATH = "Chronic_Kidney_Dsease_data.csv"   # your uploaded file
OUT_DIR = "outputs_lgbm"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Load ----------
df = pd.read_csv(DATA_PATH)
cols = df.columns.tolist()

# Target inference (your file has 'Diagnosis' as 0/1)
target_col = "Diagnosis" if "Diagnosis" in cols else cols[-1]
y = df[target_col].copy()

# Features
X_raw = df.drop(columns=[target_col]).copy()

# ---------- Split numeric / categorical ----------
num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X_raw.columns if c not in num_cols]

# ---------- Impute ----------
num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")

X_num = pd.DataFrame(num_imputer.fit_transform(X_raw[num_cols]) if num_cols else [],
                     columns=num_cols) if num_cols else pd.DataFrame(index=X_raw.index)
X_cat = pd.DataFrame(cat_imputer.fit_transform(X_raw[cat_cols]) if cat_cols else [],
                     columns=cat_cols) if cat_cols else pd.DataFrame(index=X_raw.index)

# ---------- Encode categoricals ----------
label_encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    X_cat[c] = le.fit_transform(X_cat[c].astype(str))
    label_encoders[c] = le

# ---------- Combine ----------
if num_cols and cat_cols:
    X = pd.concat([X_num, X_cat], axis=1)
elif num_cols:
    X = X_num.copy()
else:
    X = X_cat.copy()

# ---------- Scale numerics (helps stability for some tools) ----------
scaler = StandardScaler()
if num_cols:
    X[num_cols] = scaler.fit_transform(X[num_cols])

# ---------- Train/Test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- LightGBM (handle imbalance using class_weight) ----------
lgbm = lgb.LGBMClassifier(
    random_state=42,
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight='balanced'
)
lgbm.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = lgbm.predict(X_test)
y_proba = lgbm.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)

metrics_df = pd.DataFrame([{
    "Model":"LightGBM",
    "Accuracy":acc,
    "Precision":prec,
    "Recall":rec,
    "F1":f1,
    "ROC_AUC":roc_auc
}])
metrics_df.to_csv(os.path.join(OUT_DIR, "lgbm_metrics.csv"), index=False)

print(metrics_df)

# ---------- ROC curve ----------
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("LightGBM ROC Curve")
plt.legend(loc="lower right")
plt.savefig(os.path.join(OUT_DIR, "lgbm_roc_curve.png"), dpi=200, bbox_inches="tight")
plt.close()

# ---------- Confusion matrix ----------
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(ax=ax)
plt.title("LightGBM Confusion Matrix")
plt.savefig(os.path.join(OUT_DIR, "lgbm_confusion_matrix.png"), dpi=200, bbox_inches="tight")
plt.close()

# ---------- Save artifacts ----------
joblib.dump(lgbm, os.path.join(OUT_DIR, "LightGBM_model.joblib"))
joblib.dump(num_imputer, os.path.join(OUT_DIR, "num_imputer.joblib"))
joblib.dump(cat_imputer, os.path.join(OUT_DIR, "cat_imputer.joblib"))
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))
joblib.dump(label_encoders, os.path.join(OUT_DIR, "label_encoders.joblib"))
joblib.dump(num_cols, os.path.join(OUT_DIR, "num_cols.joblib"))
joblib.dump(cat_cols, os.path.join(OUT_DIR, "cat_cols.joblib"))
joblib.dump(X.columns.tolist(), os.path.join(OUT_DIR, "feature_cols.joblib"))

meta = {
    "data_path": DATA_PATH,
    "target_col": target_col,
    "n_rows": int(df.shape[0]),
    "n_features": int(X.shape[1]),
    "numeric_cols": num_cols,
    "categorical_cols": cat_cols,
    "positive_class_ratio": float((y==1).mean())
}
with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("\nSaved outputs in:", OUT_DIR)
