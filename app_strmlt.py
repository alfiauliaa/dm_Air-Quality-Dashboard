import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import confusion_matrix
import json

# Konfigurasi folder upload
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Muat LabelEncoder dan pemetaan
le_target = joblib.load('models/label_encoder_target.joblib')
risk_mapping = joblib.load('models/risk_mapping.joblib')

# Definisikan fitur untuk setiap metode seleksi
selected_features = {
    'Chi2': ['Source', 'pm10', 'pm25', 'aqi', 'Asthma_Categorical'],
    'SFS': ['pm25', 'aqi', 'pm10', 'Asthma_Prevalence', 'Asthma_Categorical'],
    'No Selection': ['pm25', 'aqi', 'pm10', 'Source', 'Asthma_Prevalence', 'Asthma_Categorical']
}

# Muat model
models = {}
for method in selected_features.keys():
    method_key = method.lower().replace(' ', '_')
    models[method] = {
        'dt': joblib.load(f'models/{method_key}_dt.joblib'),
        'nb': joblib.load(f'models/{method_key}_nb.joblib'),
        'rf': joblib.load(f'models/{method_key}_rf.joblib'),
        'xgb': joblib.load(f'models/{method_key}_xgb.joblib')
    }

# Fungsi untuk mengonversi input Source dan Asthma_Categorical
def convert_input(value, feature):
    if pd.isna(value):
        return 0  # Default untuk nilai null
    if feature == 'Source':
        return {'asia': 0, 'india': 1}.get(str(value).strip().lower(), 0)
    elif feature == 'Asthma_Categorical':
        return {'rendah': 0, 'tinggi': 1}.get(str(value).strip().lower(), 0)
    else:
        try:
            return float(value)
        except (ValueError, TypeError):
            return 0.0

# Streamlit UI
st.title("Prediksi Kualitas Udara")

# Sidebar untuk navigasi
page = st.sidebar.selectbox("Pilih Halaman", ["Home", "Upload CSV"])

if page == "Home":
    st.header("Prediksi Kualitas Udara")
    
    # Pilih metode seleksi fitur
    feature_selection = st.selectbox(
        "Pilih Metode Seleksi Fitur",
        ["-- Pilih --"] + list(selected_features.keys())
    )
    
    if feature_selection != "-- Pilih --":
        features = selected_features[feature_selection]
        
        # Form input untuk setiap fitur
        st.subheader("Masukkan Data")
        input_data = {}
        for feature in features:
            if feature == 'Source':
                input_data[feature] = st.selectbox(feature, ['Asia', 'India'])
            elif feature == 'Asthma_Categorical':
                input_data[feature] = st.selectbox(feature, ['Rendah', 'Tinggi'])
            else:
                input_data[feature] = st.number_input(feature, min_value=0.0, step=0.1)
        
        if st.button("Prediksi"):
            # Validasi input
            if all(input_data.values()):
                input_data_converted = [convert_input(input_data[feature], feature) for feature in features]
                input_df = pd.DataFrame([input_data_converted], columns=features)
                
                # Prediksi
                predictions = {}
                for model_name, model in models[feature_selection].items():
                    pred_encoded = model.predict(input_df)[0]
                    predictions[model_name] = risk_mapping[pred_encoded]
                
                # Tampilkan input data
                st.subheader("Data Asli")
                input_display = pd.DataFrame([input_data], columns=features)
                st.dataframe(input_display)
                
                # Tampilkan hasil prediksi
                st.subheader(f"Hasil Prediksi ({feature_selection})")
                pred_df = pd.DataFrame(predictions.items(), columns=['Model', 'Prediksi'])
                st.dataframe(pred_df)
            else:
                st.error("Semua input harus diisi!")

elif page == "Upload CSV":
    st.header("Upload CSV untuk Prediksi Kualitas Udara")
    
    # Pilih metode seleksi fitur
    feature_selection = st.selectbox(
        "Pilih Metode Seleksi Fitur",
        ["-- Pilih --"] + list(selected_features.keys())
    )
    
    if feature_selection != "-- Pilih --":
        features = selected_features[feature_selection]
        
        # Upload file CSV
        uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
        st.info("Catatan: Untuk kolom Source, gunakan 'Asia' atau 'India'. Untuk kolom Asthma_Categorical, gunakan 'Rendah' atau 'Tinggi'. Pastikan CSV memiliki kolom sesuai metode yang dipilih. Jika CSV memiliki kolom 'Risk', analisis kesalahan akan ditampilkan.")
        
        if uploaded_file:
            # Simpan file sementara
            filepath = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
            with open(filepath, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            
            # Baca CSV
            df = pd.read_csv(filepath)
            
            # Konversi Source dan Asthma_Categorical
            df_processed = df.copy()
            if 'Source' in df_processed.columns:
                df_processed['Source'] = df_processed['Source'].apply(
                    lambda x: {'asia': 0, 'india': 1}.get(str(x).strip().lower() if isinstance(x, str) else str(x), 0)
                ).astype(int)
            if 'Asthma_Categorical' in df_processed.columns:
                df_processed['Asthma_Categorical'] = df_processed['Asthma_Categorical'].apply(
                    lambda x: {'rendah': 0, 'tinggi': 1}.get(str(x).strip().lower() if isinstance(x, str) else str(x), 0)
                ).astype(int)
            
            # Validasi kolom
            missing_cols = [col for col in features if col not in df_processed.columns]
            if missing_cols:
                st.error(f"Kolom berikut tidak ditemukan: {missing_cols}")
            else:
                # Simpan data asli untuk tampilan
                input_data = df[features].to_dict('records')
                
                # Cek apakah kolom Risk ada
                has_risk = 'Risk' in df_processed.columns
                misclassified = {}
                confusion_matrices = {}
                error_rates = {}
                
                # Prediksi
                results = []
                for idx, row in df_processed.iterrows():
                    input_data_row = pd.DataFrame([row[features]], columns=features)
                    row_predictions = {}
                    for model_name, model in models[feature_selection].items():
                        pred_encoded = model.predict(input_data_row)[0]
                        row_predictions[model_name] = risk_mapping[pred_encoded]
                    results.append({k: str(v) for k, v in row_predictions.items()})
                
                # Pagination
                page = st.number_input("Halaman", min_value=1, value=1, step=1)
                per_page = 20
                start_idx = (page - 1) * per_page
                end_idx = start_idx + per_page
                input_data_paginated = input_data[start_idx:end_idx]
                results_paginated = results[start_idx:end_idx]
                total_pages = (len(input_data) + per_page - 1) // per_page
                
                # Tampilkan data asli
                st.subheader("Data Asli")
                st.dataframe(pd.DataFrame(input_data_paginated))
                
                # Tampilkan hasil prediksi
                st.subheader(f"Hasil Prediksi ({feature_selection})")
                results_df = pd.DataFrame(results_paginated)
                st.dataframe(results_df)
                
                # Navigasi halaman
                col1, col2, col3 = st.columns([1, 3, 1])
                if page > 1:
                    with col1:
                        if st.button("Previous"):
                            page -= 1
                            st.experimental_rerun()
                with col2:
                    st.write(f"Halaman {page} dari {total_pages}")
                if page < total_pages:
                    with col3:
                        if st.button("Next"):
                            page += 1
                            st.experimental_rerun()
                
                # Analisis kesalahan jika kolom Risk ada
                if has_risk:
                    st.subheader(f"Analisis Kesalahan ({feature_selection})")
                    y_actual = df_processed['Risk'].values
                    y_actual = [str(x).strip().capitalize() for x in y_actual if pd.notna(x)]
                    
                    valid_risk_values = set(risk_mapping.values())
                    invalid_values = [val for val in pd.unique(y_actual) if val not in valid_risk_values]
                    if invalid_values:
                        st.error(f"Kolom 'Risk' berisi nilai yang tidak valid: {invalid_values}. Harus salah satu dari {list(risk_mapping.values())}.")
                    else:
                        y_actual_encoded = le_target.transform(y_actual)
                        
                        for model_name, model in models[feature_selection].items():
                            input_data_df = df_processed[features]
                            y_pred_encoded = model.predict(input_data_df)
                            y_pred = [risk_mapping[p] for p in y_pred_encoded]
                            
                            cm = confusion_matrix(y_actual_encoded, y_pred_encoded, labels=range(len(risk_mapping)))
                            confusion_matrices[model_name] = cm.tolist()
                            
                            misclassified_idx = np.where(y_pred_encoded != y_actual_encoded)[0]
                            error_rate = (len(misclassified_idx) / len(df_processed)) * 100
                            error_rates[model_name] = round(error_rate, 2)
                            
                            if len(misclassified_idx) > 0:
                                misclassified_df = df_processed.iloc[misclassified_idx][features + ['Risk']].copy()
                                misclassified_df['Predicted'] = [y_pred[i] for i in misclassified_idx]
                                misclassified_df = misclassified_df.head(5)
                                if 'Source' in misclassified_df.columns:
                                    misclassified_df['Source'] = misclassified_df['Source'].map({0: 'Asia', 1: 'India'})
                                if 'Asthma_Categorical' in misclassified_df.columns:
                                    misclassified_df['Asthma_Categorical'] = misclassified_df['Asthma_Categorical'].map({0: 'Rendah', 1: 'Tinggi'})
                                misclassified[model_name] = misclassified_df.to_dict('records')
                            else:
                                misclassified[model_name] = []
                        
                        # Tampilkan error rates
                        for model_name, rate in error_rates.items():
                            st.write(f"Persentase data yang salah diprediksi untuk {model_name.upper()}: {rate}%")
                        
                        # Tampilkan confusion matrices
                        st.subheader("Confusion Matrix")
                        for model_name in ['dt', 'nb', 'rf', 'xgb']:
                            st.write(f"{model_name.upper()}")
                            cm_df = pd.DataFrame(
                                confusion_matrices[model_name],
                                index=risk_mapping.values(),
                                columns=risk_mapping.values()
                            )
                            st.dataframe(cm_df)
                        
                        # Tampilkan baris yang salah diprediksi
                        st.subheader("Baris yang Salah Diprediksi")
                        for model_name, rows in misclassified.items():
                            st.write(f"{model_name.upper()}")
                            if rows:
                                st.dataframe(pd.DataFrame(rows))
                            else:
                                st.write(f"Tidak ada data yang salah diprediksi untuk {model_name.upper()}.")