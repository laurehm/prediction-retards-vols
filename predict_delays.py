import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score
)

#Chargement + filtrage

# Données : https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024
df = pd.read_csv("flight_data_2024.csv", low_memory=False)
df = df[(df["cancelled"] == 0) & (df["diverted"] == 0)]

print("Taille dataset (après filtrage) :", df.shape)

# Cible binaire (retard à l'arrivée >= 15 min)

LATE_THRESHOLD_MINUTES = 15
df["late"] = (df["arr_delay"] >= LATE_THRESHOLD_MINUTES).astype(int)

print(f"Proportion de vols en retard ≥{LATE_THRESHOLD_MINUTES} min :")
print(df["late"].mean())

#Nettoyage

def hhmm_to_minutes(x):
    if pd.isna(x):
        return np.nan
    x = int(x)
    return (x // 100) * 60 + (x % 100)

df["crs_dep_minutes"] = df["crs_dep_time"].apply(hhmm_to_minutes)

features = [
    "month",
    "day_of_week",
    "crs_elapsed_time",
    "distance",
    "crs_dep_minutes",
    "op_unique_carrier",
    "origin",
    "dest"
]

X = df[features]
y = df["late"]

# Encoding
numeric_features = [
    "month",
    "day_of_week",
    "crs_elapsed_time",
    "distance",
    "crs_dep_minutes"
]

categorical_features = [
    "op_unique_carrier",
    "origin",
    "dest"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

#Modèle : Régression logistique

model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=-1
    ))
])

# Train / Validation / Test

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("\nTailles des splits :")
print("Train      :", X_train.shape)
print("Validation :", X_val.shape)
print("Test       :", X_test.shape)

# Entraînement


model.fit(X_train, y_train)

preprocessor = model.named_steps["preprocess"]
feature_names = preprocessor.get_feature_names_out()
coefs = model.named_steps["classifier"].coef_[0]

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coef": coefs
})

coef_df["abs_coef"] = coef_df["coef"].abs()

# Extraire le nom de la variable d'origine
coef_df["group"] = coef_df["feature"].str.split("__").str[1].str.split("_").str[0]

# Agrégation par variable
importance = (
    coef_df
    .groupby("group")["abs_coef"]
    .sum()
    .sort_values(ascending=False)
)

print("Importance des variables (agrégée) :")
print(importance)


#Choix du seuil sur VALIDATION

y_val_proba = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.05, 0.51, 0.05)
best_threshold = None
best_f1 = -1

print("\n=== Validation : Precision / Recall / F1 ===")
print("Seuil | Precision | Recall | F1")

for t in thresholds:
    y_val_pred = (y_val_proba >= t).astype(int)

    p = precision_score(y_val, y_val_pred, zero_division=0)
    r = recall_score(y_val, y_val_pred, zero_division=0)
    f1 = f1_score(y_val, y_val_pred, zero_division=0)

    print(f"{t:.2f}  |  {p:.3f}     |  {r:.3f}   |  {f1:.3f}")

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

print("\nSeuil optimal (F1 max sur validation) :", best_threshold)
print("F1 validation :", best_f1)

#Évaluation finale sur TEST

y_test_proba = model.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_proba >= best_threshold).astype(int)

print("\n=== TEST : Évaluation finale ===")
print("Seuil utilisé :", best_threshold)

print("Accuracy :", accuracy_score(y_test, y_test_pred))
print("AUC ROC :", roc_auc_score(y_test, y_test_proba))

print("\nRapport de classification :")
print(classification_report(y_test, y_test_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_test_pred))

#Courbe ROC (TEST)

fpr, tpr, _ = roc_curve(y_test, y_test_proba) 
plt.figure(figsize=(7, 5)) 
plt.plot(fpr, tpr, label="Logistic Regression") 
plt.plot([0, 1], [0, 1], linestyle="--") 
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate") 
plt.title(f"ROC – Régression logistique (retard ≥ {LATE_THRESHOLD_MINUTES} min)") 
plt.legend()
plt.grid(True) 
plt.show()