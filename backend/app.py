import os
import json
from typing import Dict, Any

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import joblib

# Reuse preprocessing utilities from training pipeline
# The training file lives one level up from backend/
import sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from insurance_risk_pipeline import (
    normalize_text,
    DISH_ALIAS,
    build_food_metadata,
    attach_nutrition,
    convert_height_to_meters,
    clean_weight,
    recompute_bmi,
)

app = Flask(__name__)
CORS(app)

# Paths
MODEL_PATH = os.path.join(BASE_DIR, 'insurance_risk_model.pkl')
PROCESSED_CSV = os.path.join(BASE_DIR, 'processed_risk_data.csv')
FOOD_CSV = os.path.join(BASE_DIR, 'datasets', 'Dataset_IndianFood.csv')

# Load artifacts
clf = joblib.load(MODEL_PATH)
df_processed = pd.read_csv(PROCESSED_CSV)

# Classes mapping consistent with LabelEncoder's default (sorted labels)
CLASSES = sorted(df_processed['risk_category'].astype(str).unique())

# Food metadata for dish enrichment
try:
    df_food = pd.read_csv(FOOD_CSV)
    food_meta = build_food_metadata(df_food)
except Exception:
    df_food = pd.DataFrame()
    food_meta = pd.DataFrame(columns=['name_norm', 'diet', 'course', 'state', 'region', 'prep_time', 'cook_time', 'flavor_profile'])

# Defaults from processed dataset
DEFAULTS = {
    'qualification': df_processed.get('qualification', pd.Series(['Bachelors'])).mode().iloc[0],
    'employment_status': df_processed.get('employment_status', pd.Series(['Employed'])).mode().iloc[0],
    'covid_vaccine': df_processed.get('covid_vaccine', pd.Series(['Yes'])).mode().iloc[0],
    'marital_status': df_processed.get('marital_status', pd.Series(['Single'])).mode().iloc[0],
    'salary': float(df_processed.get('salary', pd.Series([20000])).median()),
}

# Premium mapping
PREMIUM_MAP = {
    'Low Risk': 500,
    'Medium Risk': 900,
    'High Risk': 1800,
}

# Helper: build model-ready single-row DataFrame
CATEGORICAL_COLS = [
    'gender', 'qualification', 'employment_status', 'covid_vaccine', 'marital_status',
    'city', 'diet', 'course', 'region', 'flavor_profile', 'favourite_dish_norm'
]
NUMERIC_COLS = [
    'age', 'salary', 'BMI_clean', 'nutri_calories', 'nutri_fat', 'nutri_protein',
    'nutri_carbs', 'prep_time', 'cook_time'
]


def build_features(payload: Dict[str, Any]) -> pd.DataFrame:
    age = float(payload.get('age', np.nan))
    gender = str(payload.get('gender', 'Other'))
    city = str(payload.get('city', 'Unknown'))
    employment_status = str(payload.get('employment_status', DEFAULTS['employment_status']))
    marital_status = str(payload.get('marital_status', DEFAULTS['marital_status']))
    favourite_dish = str(payload.get('favourite_dish', 'Biryani'))

    # Optional inputs not in frontend: use defaults
    qualification = str(payload.get('qualification', DEFAULTS['qualification']))
    covid_vaccine = str(payload.get('covid_vaccine', DEFAULTS['covid_vaccine']))
    salary = float(payload.get('salary', DEFAULTS['salary']))

    # Height/weight
    height_cm = payload.get('height_cm')
    weight_kg = payload.get('weight_kg')

    try:
        height_cm = float(height_cm) if height_cm is not None else np.nan
    except Exception:
        height_cm = np.nan
    try:
        weight_kg = float(weight_kg) if weight_kg is not None else np.nan
    except Exception:
        weight_kg = np.nan

    # Convert to meters using training rules (accept cm or meters or feet-like)
    height_m = convert_height_to_meters(height_cm if pd.notna(height_cm) else np.nan)
    weight_clean = clean_weight(weight_kg)
    bmi_clean = recompute_bmi(weight_clean, height_m)

    # Normalize dish and alias
    fav_norm = normalize_text(favourite_dish)
    fav_norm = DISH_ALIAS.get(fav_norm, fav_norm)

    # Assemble base row, then enrich with dish metadata and nutrition
    row = pd.DataFrame([
        {
            'age': age,
            'city': city,
            'weight': weight_clean,
            'height': height_cm,  # keep raw cm for reference; BMI uses meters above
            'BMI_clean': bmi_clean,
            'salary': salary,
            'gender': gender,
            'qualification': qualification,
            'employment_status': employment_status,
            'covid_vaccine': covid_vaccine,
            'marital_status': marital_status,
            'favourite_dish': favourite_dish,
            'favourite_dish_norm': fav_norm,
        }
    ])

    # Merge food metadata on normalized dish name if available
    if not food_meta.empty:
        row = row.merge(food_meta, how='left', left_on='favourite_dish_norm', right_on='name_norm')

    # Nutrition enrichment (adds nutri_* columns, with fallbacks)
    row = attach_nutrition(row)

    # Fill missing strings for downstream categorical columns
    for c in ['diet', 'course', 'region', 'flavor_profile']:
        if c not in row:
            row[c] = 'unknown'
        row[c] = row[c].fillna('unknown')

    # Prep/cook time numeric
    for nc in ['prep_time', 'cook_time']:
        if nc in row:
            row[nc] = pd.to_numeric(row[nc], errors='coerce').fillna(row[nc].median() if pd.notna(row[nc].median()) else 0)
        else:
            row[nc] = 0

    # Final selection/ordering
    features = row[CATEGORICAL_COLS + NUMERIC_COLS].copy()

    # Simple imputations for age/BMI/nutrition if missing
    if pd.isna(features.loc[0, 'age']):
        features.loc[0, 'age'] = float(df_processed['age'].median())
    if pd.isna(features.loc[0, 'BMI_clean']):
        features.loc[0, 'BMI_clean'] = float(df_processed['BMI_clean'].median())
    for col in ['nutri_calories', 'nutri_fat', 'nutri_protein', 'nutri_carbs']:
        if pd.isna(features.loc[0, col]):
            features.loc[0, col] = float(df_processed[col].median())

    return features


def predict_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    X = build_features(payload)
    # Predict probabilities and select top class
    proba = clf.predict_proba(X)[0]
    top_idx = int(np.argmax(proba))
    risk_label = CLASSES[top_idx] if top_idx < len(CLASSES) else 'Medium Risk'
    confidence = float(proba[top_idx]) if 0 <= top_idx < len(proba) else 0.0
    premium = PREMIUM_MAP.get(risk_label, 900)
    return {
        'risk_category': risk_label,
        'premium': premium,
        'confidence': round(confidence, 4),
    }


@app.route('/options', methods=['GET'])
def get_options():
    # Cities from processed data
    cities = sorted([c for c in df_processed['city'].dropna().astype(str).unique() if c])
    # Favorite dishes from processed data (original values)
    dishes = sorted([d for d in df_processed['favourite_dish'].dropna().astype(str).unique() if d])
    # Employment, marital status, gender
    employment = sorted([e for e in df_processed['employment_status'].dropna().astype(str).unique() if e])
    marital = sorted([m for m in df_processed['marital_status'].dropna().astype(str).unique() if m])
    genders = sorted([g for g in df_processed['gender'].dropna().astype(str).unique() if g])
    # Ensure UI-expected gender options
    for g in ['Male', 'Female', 'Other']:
        if g not in genders:
            genders.append(g)
    genders = sorted(genders)

    return jsonify({
        'cities': cities,
        'favourite_dishes': dishes,
        'employment_statuses': employment,
        'marital_statuses': marital,
        'genders': genders,
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({'error': 'Invalid JSON'}), 400

    try:
        result = predict_payload(payload)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def stats():
    try:
        # Risk distribution
        risk_counts = (
            df_processed['risk_category']
            .astype(str)
            .value_counts()
            .reindex(['Low Risk', 'Medium Risk', 'High Risk'])
            .fillna(0)
            .astype(int)
            .to_dict()
        )

        # City-wise segment: for top cities by count
        top_cities = df_processed['city'].astype(str).value_counts().head(10).index.tolist()
        seg = (
            df_processed[df_processed['city'].astype(str).isin(top_cities)]
            .groupby(['city', 'risk_category']).size().unstack(fill_value=0)
            .reindex(columns=['Low Risk', 'Medium Risk', 'High Risk'], fill_value=0)
        )
        city_wise = {
            'cities': list(seg.index.astype(str)),
            'low': seg['Low Risk'].astype(int).tolist() if 'Low Risk' in seg else [0]*len(seg),
            'medium': seg['Medium Risk'].astype(int).tolist() if 'Medium Risk' in seg else [0]*len(seg),
            'high': seg['High Risk'].astype(int).tolist() if 'High Risk' in seg else [0]*len(seg),
        }

        return jsonify({'risk_distribution': risk_counts, 'city_wise': city_wise})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
