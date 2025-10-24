import os
import re
import json
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import shap
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------
# Config
# ------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "datasets")
PARTICIPANTS_CSV = os.path.join(DATA_DIR, "Dataset_Participents_SEPM.csv")
FOOD_CSV = os.path.join(DATA_DIR, "Dataset_IndianFood.csv")

PROCESSED_CSV_OUT = os.path.join(os.path.dirname(__file__), "processed_risk_data.csv")
MODEL_OUT = os.path.join(os.path.dirname(__file__), "insurance_risk_model.pkl")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ------------------------------
# Utilities
# ------------------------------

def normalize_text(s: str) -> str:
    """Normalize dish and text fields for joining (lowercase, strip, alnum+space)."""
    if pd.isna(s):
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def convert_height_to_meters(height_val: float) -> float:
    """Convert messy height entries to meters.

    Rules:
    - If value between 4 and 8: assume feet (e.g., 5.6 ft) and convert to meters.
    - If value between 2.0 and 3.0: assume meters, return as-is.
    - If value > 100 and < 250: assume centimeters.
    - Otherwise: return np.nan (invalid).
    """
    if pd.isna(height_val):
        return np.nan
    try:
        h = float(height_val)
    except Exception:
        return np.nan

    if 4.0 <= h <= 8.0:
        # feet to cm -> to meters
        return (h * 30.48) / 100.0
    if 2.0 <= h <= 3.0:
        return h
    if 100.0 < h < 250.0:
        return h / 100.0
    return np.nan


def clean_weight(weight_val: float) -> float:
    """Filter implausible weights; return NaN if outside [30, 200] kg."""
    if pd.isna(weight_val):
        return np.nan
    try:
        w = float(weight_val)
    except Exception:
        return np.nan
    if 30.0 <= w <= 200.0:
        return w
    return np.nan


def recompute_bmi(weight_kg: float, height_m: float) -> float:
    if pd.isna(weight_kg) or pd.isna(height_m) or height_m <= 0:
        return np.nan
    return weight_kg / (height_m ** 2)


# Built-in nutrition lookup for observed favorite dishes (per serving, approximate)
# calories (kcal), fat_g, protein_g, carbs_g
NUTRITION_LOOKUP = {
    normalize_text("biryani"): {"calories": 500, "fat": 18, "protein": 22, "carbs": 60, "diet": "non vegetarian", "course": "main course"},
    normalize_text("daal"): {"calories": 230, "fat": 7, "protein": 12, "carbs": 30, "diet": "vegetarian", "course": "main course"},
    normalize_text("dal"): {"calories": 230, "fat": 7, "protein": 12, "carbs": 30, "diet": "vegetarian", "course": "main course"},
    normalize_text("karahi ghosht"): {"calories": 420, "fat": 28, "protein": 28, "carbs": 8, "diet": "non vegetarian", "course": "main course"},
    normalize_text("saag"): {"calories": 180, "fat": 9, "protein": 8, "carbs": 20, "diet": "vegetarian", "course": "main course"},
    normalize_text("naan haleem"): {"calories": 650, "fat": 25, "protein": 32, "carbs": 80, "diet": "non vegetarian", "course": "main course"},
    normalize_text("naan"): {"calories": 300, "fat": 10, "protein": 9, "carbs": 46, "diet": "vegetarian", "course": "main course"},
}

# Manual alias mapping from participant favorites -> IndianFood 'name' where possible
DISH_ALIAS = {
    normalize_text("biryani"): normalize_text("Biryani"),
    normalize_text("daal"): normalize_text("Dal tadka"),  # one common dal variant
    normalize_text("karahi ghosht"): normalize_text("Vindaloo"),  # approximate spicy meat curry
    normalize_text("saag"): normalize_text("Makki di roti sarson da saag"),
    normalize_text("naan haleem"): normalize_text("Naan"),  # partial match; Haleem missing in dataset
}


def build_food_metadata(df_food: pd.DataFrame) -> pd.DataFrame:
    """Prepare Indian food metadata for merging (no nutrition in file, but keep tags)."""
    meta = df_food.copy()
    meta["name_norm"] = meta["name"].map(normalize_text)
    meta = meta[["name_norm", "diet", "course", "state", "region", "prep_time", "cook_time", "flavor_profile"]]
    meta = meta.drop_duplicates("name_norm")
    return meta


def attach_nutrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attach nutrition estimates via lookup; fallback to course/diet defaults if missing."""
    def lookup(row):
        key = row.get("favourite_dish_norm", "")
        if key in NUTRITION_LOOKUP:
            return NUTRITION_LOOKUP[key]
        # if merged metadata exists, we can infer rough defaults by course/diet
        course = row.get("course", "")
        diet = row.get("diet", "")
        # very rough defaults
        if course == "main course" and diet == "non vegetarian":
            return {"calories": 500, "fat": 20, "protein": 25, "carbs": 45}
        if course == "main course" and diet == "vegetarian":
            return {"calories": 380, "fat": 14, "protein": 12, "carbs": 55}
        if course == "snack":
            return {"calories": 300, "fat": 12, "protein": 6, "carbs": 40}
        if course == "dessert":
            return {"calories": 420, "fat": 16, "protein": 6, "carbs": 70}
        # final fallback
        return {"calories": 400, "fat": 15, "protein": 10, "carbs": 50}

    nutri = df.apply(lookup, axis=1).apply(pd.Series)
    nutri.columns = [f"nutri_{c}" for c in nutri.columns]
    return pd.concat([df, nutri], axis=1)


def engineer_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Create a composite risk score using BMI + Nutrition + Age + simple lifestyle proxies.

    Score components (z-scored then weighted):
    - BMI_clean (w=0.35)
    - nutri_calories (w=0.25)
    - nutri_fat (w=0.20)
    - age (w=0.20)
    Map to categories by tertiles: Low/Medium/High.
    """
    out = df.copy()
    # Z-score helper
    def z(x):
        x = x.astype(float)
        return (x - x.mean()) / (x.std(ddof=0) + 1e-8)

    for col in ["BMI_clean", "nutri_calories", "nutri_fat", "age"]:
        if col not in out:
            out[col] = np.nan
        out[f"z_{col}"] = z(out[col].fillna(out[col].median()))

    out["health_risk_score"] = (
        0.35 * out["z_BMI_clean"]
        + 0.25 * out["z_nutri_calories"]
        + 0.20 * out["z_nutri_fat"]
        + 0.20 * out["z_age"]
    )

    # tertile cut
    tertiles = out["health_risk_score"].quantile([0.33, 0.66]).values
    def to_cat(s):
        if s <= tertiles[0]:
            return "Low Risk"
        if s <= tertiles[1]:
            return "Medium Risk"
        return "High Risk"

    out["risk_category"] = out["health_risk_score"].apply(to_cat)
    return out


def main():
    # ------------------------------
    # Load datasets
    # ------------------------------
    df_p = pd.read_csv(PARTICIPANTS_CSV)
    df_f = pd.read_csv(FOOD_CSV)

    # ------------------------------
    # Basic cleaning and normalization
    # ------------------------------
    df = df_p.copy()

    # Normalize favorite dish for joining
    df["favourite_dish_norm"] = df["favourite_dish"].map(normalize_text)

    # Alias map to IndianFood naming
    df["food_name_norm"] = df["favourite_dish_norm"].map(lambda x: DISH_ALIAS.get(x, x))

    # Prepare Indian food metadata
    food_meta = build_food_metadata(df_f)

    # Merge metadata on normalized dish name
    df = df.merge(food_meta, how="left", left_on="food_name_norm", right_on="name_norm")

    # Attach nutrition estimates
    df = attach_nutrition(df)

    # Age cleanup
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df.loc[(df["age"] < 15) | (df["age"] > 100), "age"] = np.nan

    # Height/Weight cleanup
    df["height_m"] = df["height"].apply(convert_height_to_meters)
    df["weight_kg"] = df["weight"].apply(clean_weight)

    # Recompute BMI
    df["BMI_clean"] = df.apply(lambda r: recompute_bmi(r["weight_kg"], r["height_m"]), axis=1)

    # If recomputed BMI still NaN, fallback to provided BMI when plausible
    bmi_provided = pd.to_numeric(df["BMI"], errors="coerce")
    bmi_provided = bmi_provided.mask((bmi_provided < 10) | (bmi_provided > 60))
    df["BMI_clean"] = df["BMI_clean"].fillna(bmi_provided)

    # Final BMI imputation by median
    df["BMI_clean"] = df["BMI_clean"].fillna(df["BMI_clean"].median())

    # Simple imputations for age and salary
    df["age"] = df["age"].fillna(df["age"].median())
    df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
    df.loc[(df["salary"] < 0) | (df["salary"] > 1e7), "salary"] = np.nan
    df["salary"] = df["salary"].fillna(df["salary"].median())

    # Fill minimal missing for food metadata strings
    for c in ["diet", "course", "state", "region", "flavor_profile"]:
        if c in df:
            df[c] = df[c].fillna("unknown")

    # ------------------------------
    # Engineer risk score/label
    # ------------------------------
    df = engineer_risk_score(df)

    # ------------------------------
    # Prepare features for modeling
    # ------------------------------
    target_col = "risk_category"

    # Candidate features
    categorical_cols = [
        "gender",
        "qualification",
        "employment_status",
        "covid_vaccine",
        "marital_status",
        "city",
        "diet",
        "course",
        "region",
        "flavor_profile",
        "favourite_dish_norm",
    ]

    numeric_cols = [
        "age",
        "salary",
        "BMI_clean",
        "nutri_calories",
        "nutri_fat",
        "nutri_protein",
        "nutri_carbs",
        "prep_time",
        "cook_time",
    ]

    # Coerce numerics
    for nc in ["prep_time", "cook_time"]:
        if nc in df:
            df[nc] = pd.to_numeric(df[nc], errors="coerce").fillna(df[nc].median())
        else:
            df[nc] = 0

    # Split
    X = df[categorical_cols + numeric_cols]
    y = df[target_col].astype(str)
    
    # Encode target labels for XGBoost
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Preprocess pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
    )

    clf = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )

    # Train
    clf.fit(X_train, y_train)

    # Predict
    y_pred_enc = clf.predict(X_test)
    y_pred = le.inverse_transform(y_pred_enc)
    y_test_labels = le.inverse_transform(y_test)

    # ------------------------------
    # Evaluation
    # ------------------------------
    acc = accuracy_score(y_test_labels, y_pred)
    f1 = f1_score(y_test_labels, y_pred, average="weighted")
    print("Accuracy:", round(acc, 4))
    print("F1-score (weighted):", round(f1, 4))
    print("\nClassification report:\n", classification_report(y_test_labels, y_pred))

    cm = confusion_matrix(y_test_labels, y_pred, labels=["Low Risk", "Medium Risk", "High Risk"])
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Low","Med","High"], yticklabels=["Low","Med","High"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    # ------------------------------
    # Feature importance (XGBoost)
    # ------------------------------
    # Extract trained underlying booster
    booster = clf.named_steps["model"]
    # Get feature names after OHE + scaler
    ohe: OneHotEncoder = clf.named_steps["preprocess"].named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out(categorical_cols))
    feature_names = cat_feature_names + numeric_cols

    importance = booster.feature_importances_
    # Align length if mismatch due to dropped features
    n = min(len(importance), len(feature_names))
    imp_df = pd.DataFrame({"feature": feature_names[:n], "importance": importance[:n]})
    imp_df = imp_df.sort_values("importance", ascending=False).head(20)

    plt.figure(figsize=(8,6))
    sns.barplot(data=imp_df, x="importance", y="feature", palette="viridis")
    plt.title("Top Feature Importances (XGBoost)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=200)
    plt.close()

    # ------------------------------
    # Visualizations
    # ------------------------------
    # Risk distribution
    plt.figure(figsize=(5,4))
    sns.countplot(data=df, x="risk_category", order=["Low Risk", "Medium Risk", "High Risk"], palette=["#7fc97f", "#fdc086", "#ef3b2c"])
    plt.title("Risk Category Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "risk_distribution.png"), dpi=200)
    plt.close()

    # Risk by location (city)
    top_cities = df["city"].value_counts().head(10).index.tolist()
    plt.figure(figsize=(9,6))
    sns.countplot(data=df[df["city"].isin(top_cities)], x="city", hue="risk_category",
                  order=top_cities, hue_order=["Low Risk", "Medium Risk", "High Risk"],
                  palette=["#7fc97f", "#fdc086", "#ef3b2c"])
    plt.title("Risk by City (Top 10)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "risk_by_city.png"), dpi=200)
    plt.close()

    # BMI vs Risk scatter
    plt.figure(figsize=(6,5))
    sns.scatterplot(data=df, x="BMI_clean", y="age", hue="risk_category",
                    hue_order=["Low Risk", "Medium Risk", "High Risk"],
                    palette=["#7fc97f", "#fdc086", "#ef3b2c"], alpha=0.8)
    plt.title("BMI vs Age by Risk Category")
    plt.xlabel("BMI (clean)")
    plt.ylabel("Age")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "bmi_vs_age_risk.png"), dpi=200)
    plt.close()

    # ------------------------------
    # SHAP explainability
    # ------------------------------
    # Fit a small background sample for SHAP to keep it lightweight
    try:
        # Transform a sample
        X_sample = X_train.sample(min(50, len(X_train)), random_state=42)
        processed_sample = clf.named_steps["preprocess"].transform(X_sample)
        explainer = shap.TreeExplainer(booster)
        shap_values = explainer(processed_sample)

        # Summary plot (bar)
        shap.plots.bar(shap_values, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "shap_summary_bar.png"), dpi=200)
        plt.close()

        # Beeswarm plot
        shap.plots.beeswarm(shap_values, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "shap_beeswarm.png"), dpi=200)
        plt.close()
    except Exception as e:
        print("SHAP plotting skipped due to:", str(e))

    # ------------------------------
    # Save artifacts
    # ------------------------------
    df_out_cols = [
        "age", "city", "weight", "height", "BMI_clean", "salary", "gender", "qualification",
        "employment_status", "covid_vaccine", "marital_status", "favourite_dish", "diet", "course",
        "region", "nutri_calories", "nutri_fat", "nutri_protein", "nutri_carbs", "health_risk_score",
        "risk_category"
    ]
    df_out = df[df_out_cols].copy()
    df_out.to_csv(PROCESSED_CSV_OUT, index=False)

    joblib.dump(clf, MODEL_OUT)
    print(f"Saved processed data to: {PROCESSED_CSV_OUT}")
    print(f"Saved trained model to: {MODEL_OUT}")
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
