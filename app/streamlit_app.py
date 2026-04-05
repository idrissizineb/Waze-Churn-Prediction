import streamlit as st
import pandas as pd
import numpy as np
import datetime
import joblib
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent

# Joblib artifacts: notebook often saves to notebook/; prefer models/ for deployment
_MODEL_DIRS = [ROOT_DIR / "models", ROOT_DIR / "notebook", APP_DIR]


def _joblib_path(name: str) -> Path:
    for d in _MODEL_DIRS:
        p = d / name
        if p.is_file():
            return p
    searched = ", ".join(str(d / name) for d in _MODEL_DIRS)
    raise FileNotFoundError(
        f"Missing {name}. Searched: {searched}. "
        "Run the export cells in notebook/Waze_final.ipynb (joblib.dump) or copy the "
        ".joblib files into the project models/ folder."
    )


# --- Load model and preprocessing objects ---
model = joblib.load(_joblib_path("best_brf_model.joblib"))
imputer = joblib.load(_joblib_path("imputer.joblib"))
scaler = joblib.load(_joblib_path("scaler.joblib"))

# --- Load features for notifications ---
features_df = pd.read_csv(ROOT_DIR / "data" / "features.csv")
notification_features = features_df.columns.tolist()

# --- Load notifications table ---
notifications = pd.read_csv(ROOT_DIR / "notebook" / "experiments" / "notifications_table.csv")

# Page title
st.markdown("<h1 style='text-align:center; color:#4B8BBE;'>🧠 Prédiction de Churn + Notification personnalisée</h1>", unsafe_allow_html=True)

# --- User input form ---
user_input = {}
input_cols = ['sessions', 'drives', 'total_sessions', 'n_days_after_onboarding',
              'driven_km_drives', 'duration_minutes_drives', 'activity_days',
              'driving_days', 'device',
              'total_navigations_fav1', 'total_navigations_fav2']

float_cols = ['driven_km_drives', 'duration_minutes_drives']

with st.form(key="user_input_form"):
    for col in input_cols:
        if col == "device":
            user_input[col] = st.selectbox("Device utilisé", ["android", "ios"])
        elif col in float_cols:
            user_input[col] = st.number_input(col, min_value=0.0, value=1.0, step=0.1)
        else:
            user_input[col] = st.number_input(col, min_value=0, value=1, step=1)

    submit_button = st.form_submit_button(label="Prédire le churn")

if not submit_button:
    st.info("Remplissez les informations et cliquez sur 'Prédire le churn'.")
else:
    # --- Convert input to DataFrame ---
    X = pd.DataFrame([user_input])

    # --- Feature engineering ---
    X["session_ratio"] = X["sessions"] / X["total_sessions"].replace(0, 1)
    X["session_per_day"] = X["sessions"] / X["n_days_after_onboarding"].replace(0, 1)
    X["engagement_ratio"] = X["driving_days"] / X["activity_days"].replace(0, 1)
    X["total_fav_navigations"] = X["total_navigations_fav1"] + X["total_navigations_fav2"]
    X.drop(columns=["total_navigations_fav1", "total_navigations_fav2"], inplace=True)

    # --- Encode device ---
    X["device"] = X["device"].map({'android': 0, 'ios': 1})

    # --- Reorder columns to match training set ---
    model_features = ['sessions', 'drives', 'total_sessions', 'n_days_after_onboarding',
                      'driven_km_drives', 'duration_minutes_drives', 'activity_days',
                      'driving_days', 'device', 'session_ratio', 'session_per_day',
                      'engagement_ratio', 'total_fav_navigations']
    X_model = X[model_features]

    # --- Impute and scale ---
    X_imputed = pd.DataFrame(imputer.transform(X_model), columns=model_features)
    X_scaled = scaler.transform(X_imputed)

    # --- Prediction ---
    prediction = model.predict(X_scaled)[0]
    if prediction == 1:
        st.markdown("<h3 style='color:#d62728;'>🚩 L'utilisateur risque de churn.</h3>", unsafe_allow_html=True)
    else:
        st.markdown("<h3 style='color:#2ca02c;'>✅ L'utilisateur est fidèle.</h3>", unsafe_allow_html=True)

    # --- Additional features for notification logic ---
    X["avg_speed_kmh"] = X["driven_km_drives"] / X["duration_minutes_drives"].replace(0, 1) * 60
    X["days_inactive"] = X["n_days_after_onboarding"] - X["activity_days"]
    X["is_new_user"] = (X["sessions"] == 1).astype(int)
    X["is_super_user"] = (X["total_sessions"] >= 100).astype(int)
    X["is_high_speed"] = (X["avg_speed_kmh"] > 130).astype(int)
    X["is_loyal_user"] = (X["n_days_after_onboarding"] >= 365).astype(int)
    X["monthly_anniversary"] = (X["n_days_after_onboarding"] % 30 == 0).astype(int)
    X["long_drive"] = (X["duration_minutes_drives"] > 60).astype(int)
    X["is_explorer"] = ((X["sessions"] > 10) & (X["days_inactive"] <= 1)).astype(int)
    X["no_fav_nav"] = (X["total_fav_navigations"] == 0).astype(int)

    # Optional birthday logic
    today = datetime.date.today()
    if "birthdate" in X.columns:
        X["is_birthday_today"] = pd.to_datetime(X["birthdate"]).dt.strftime('%m-%d') == today.strftime('%m-%d')
    else:
        X["is_birthday_today"] = False

    # --- Notification matching ---
    notif_data = X.reindex(columns=notification_features, fill_value=0).iloc[0].to_dict()

    def get_valid_notifications(user_dict, notif_df):
        valid_notifications = []
        for _, row in notif_df.iterrows():
            try:
                if eval(row["condition"], {}, user_dict):
                    valid_notifications.append(row)
            except Exception:
                pass
        return valid_notifications

    valid_notifs = get_valid_notifications(notif_data, notifications)

    st.markdown("<h2 style='color:#1f77b4;'>📢 Notifications personnalisées</h2>", unsafe_allow_html=True)

    if valid_notifs:
        notif_display_df = pd.DataFrame(valid_notifs)[["priorite", "categorie", "message"]]

        def color_priorite(val):
            colors = {
                'haut': 'background-color: #ff4c4c; color: white; font-weight:bold;',
                'moyen': 'background-color: #ffa500; color: black; font-weight:bold;',
                'faible': 'background-color: #90ee90; color: black; font-weight:bold;'
            }
            return colors.get(val.lower(), '')

        def color_categorie(val):
            colors = {
                'alerte': 'color: #d62728; font-weight:bold;',
                'info': 'color: #1f77b4; font-weight:bold;',
                'reminder': 'color: #2ca02c; font-weight:bold;'
            }
            return colors.get(val.lower(), '')

        styled_df = notif_display_df.style \
            .applymap(color_priorite, subset=["priorite"]) \
            .applymap(color_categorie, subset=["categorie"]) \
            .set_properties(**{'text-align': 'left'}) \
            .set_table_styles([{
                'selector': 'th',
                'props': [('background-color', '#f0f0f0'), ('color', '#333'), ('font-weight', 'bold')]
            }])

        st.write(styled_df.hide(axis="index").to_html(), unsafe_allow_html=True)
    else:
        st.info("Aucune notification correspondante trouvée.")
