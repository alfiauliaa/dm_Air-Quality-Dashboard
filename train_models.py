import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib
import os

# Muat dataset
df = pd.read_csv("normalized_air_quality_2023.csv")  # Ganti path jika berbeda

# Encoding kolom kategorikal untuk fitur
df_encoded = df.copy()
le_features = LabelEncoder()
for col in ['Source', 'Asthma_Categorical']:
    df_encoded[col] = le_features.fit_transform(df_encoded[col])

# Definisikan fitur terpilih berdasarkan output
selected_features = {
    'Chi2': ['Source', 'pm10', 'pm25', 'aqi', 'Asthma_Categorical'],
    'SFS': ['pm25', 'aqi', 'pm10', 'Asthma_Prevalence', 'Asthma_Categorical'],
    'No Selection': ['pm25', 'aqi', 'pm10', 'Source', 'Asthma_Prevalence', 'Asthma_Categorical']
}

# Encoding target (Risk) dan simpan pemetaan
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(df['Risk'])
# Simpan pemetaan asli ke label
risk_mapping = dict(zip(le_target.transform(le_target.classes_), le_target.classes_))

# Fungsi untuk melatih dan menyimpan model
def train_and_save_models(df, selected_features, y_encoded, risk_mapping, target_col='Risk'):
    # Validasi kolom
    required_cols = ['pm25', 'aqi', 'pm10', 'Source', 'Asthma_Prevalence', 'Asthma_Categorical', 'Risk']
    if not all(col in df.columns for col in required_cols):
        missing_cols = [col for col in required_cols if col not in df.columns]
        raise ValueError(f"Kolom yang diperlukan tidak ditemukan: {missing_cols}")

    # Direktori untuk menyimpan model
    model_dir = 'models'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # Latih model untuk setiap metode seleksi fitur
    for method, features in selected_features.items():
        print(f"\nMelatih model dengan metode {method} (Fitur: {features})")
        X = df[features]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )

        # Latih dan simpan setiap model
        models = {
            'dt': DecisionTreeClassifier(random_state=42),
            'nb': GaussianNB(),
            'rf': RandomForestClassifier(random_state=42),
            'xgb': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
        }
        for model_name, model in models.items():
            print(f"Melatih {model_name.upper()}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Evaluasi sederhana
            accuracy = accuracy_score(y_test, y_pred)
            print(f"Akurasi {model_name.upper()}: {accuracy * 100:.2f}%")

            # Simpan model
            model_path = os.path.join(model_dir, f"{method.lower().replace(' ', '_')}_{model_name}.joblib")
            joblib.dump(model, model_path)
            print(f"Model disimpan di: {model_path}")

    # Simpan LabelEncoder untuk target
    joblib.dump(le_target, os.path.join(model_dir, 'label_encoder_target.joblib'))
    joblib.dump(risk_mapping, os.path.join(model_dir, 'risk_mapping.joblib'))
    print("LabelEncoder dan pemetaan disimpan.")

# Jalankan pelatihan
if __name__ == "__main__":
    train_and_save_models(df_encoded, selected_features, y_encoded, risk_mapping, target_col='Risk')