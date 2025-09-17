from flask import Flask, request, render_template, session
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import confusion_matrix
import json

app = Flask(__name__)
app.secret_key = 'a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0'

# Konfigurasi folder upload
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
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

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        feature_selection = request.form['feature_selection']
        features = selected_features[feature_selection]
        
        # Ambil input dari form dan konversi
        input_data = []
        input_data_display = []
        for feature in features:
            value = request.form.get(feature)
            if not value:
                return render_template('index.html', error=f"Input untuk {feature} tidak boleh kosong", 
                                     feature_selection=feature_selection, features=features)
            input_data_display.append(value)
            input_data.append(convert_input(value, feature))
        
        input_df = pd.DataFrame([input_data], columns=features)
        
        # Prediksi
        predictions = {}
        for model_name, model in models[feature_selection].items():
            pred_encoded = model.predict(input_df)[0]
            predictions[model_name] = risk_mapping[pred_encoded]
        
        return render_template('index.html', 
                             predictions=predictions, 
                             feature_selection=feature_selection, 
                             features=features,
                             input_data=input_data_display)
    
    return render_template('index.html', predictions=None, feature_selection=None, features=None, input_data=None)

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    page = request.args.get('page', default=1, type=int)
    per_page = 20

    if request.method == 'POST':
        feature_selection = request.form['feature_selection']
        features = selected_features[feature_selection]
        
        file = request.files['file']
        if file and file.filename.endswith('.csv'):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            df = pd.read_csv(filepath)
            print("Kolom CSV:", df.columns.tolist())
            print("Tipe data awal Source:", df['Source'].dtype)
            print("Tipe data awal Asthma_Categorical:", df['Asthma_Categorical'].dtype)
            
            # Konversi Source dan Asthma_Categorical di CSV untuk prediksi
            df_processed = df.copy()
            if 'Source' in df_processed.columns:
                # Normalisasi hanya jika string, lalu konversi
                df_processed['Source'] = df_processed['Source'].apply(
                    lambda x: {'asia': 0, 'muslim': 1}.get(str(x).strip().lower() if isinstance(x, str) else str(x), 0)
                ).astype(int)
            if 'Asthma_Categorical' in df_processed.columns:
                df_processed['Asthma_Categorical'] = df_processed['Asthma_Categorical'].apply(
                    lambda x: {'rendah': 0, 'tinggi': 1}.get(str(x).strip().lower() if isinstance(x, str) else str(x), 0)
                ).astype(int)
            
            # Validasi kolom fitur
            missing_cols = [col for col in features if col not in df_processed.columns]
            if missing_cols:
                return render_template('upload.html', 
                                     error=f"Kolom berikut tidak ditemukan: {missing_cols}")
            
            # Simpan data asli untuk tampilan
            input_data = df[features].to_dict('records')
            
            # Cek apakah kolom Risk ada untuk analisis kesalahan
            has_risk = 'Risk' in df_processed.columns
            misclassified = {}
            confusion_matrices = {}
            error_rates = {}
            
            # Simpan prediksi
            results = []
            for idx, row in df_processed.iterrows():
                input_data_row = pd.DataFrame([row[features]], columns=features)
                row_predictions = {}
                for model_name, model in models[feature_selection].items():
                    pred_encoded = model.predict(input_data_row)[0]
                    row_predictions[model_name] = risk_mapping[pred_encoded]
                results.append({k: str(v) for k, v in row_predictions.items()})
            
            # Simpan data ke session
            session['input_data'] = json.dumps(input_data)
            session['results'] = json.dumps(results)
            session['feature_selection'] = feature_selection
            session['features'] = features
            session['has_risk'] = has_risk
            
            # Analisis kesalahan jika kolom Risk ada
            if has_risk:
                y_actual = df_processed['Risk'].values
                y_actual = [str(x).strip().capitalize() for x in y_actual if pd.notna(x)]  # Normalisasi
                
                print("Nilai unik di kolom Risk:", pd.unique(y_actual))
                print("Kategori yang dikenali:", list(risk_mapping.values()))
                
                valid_risk_values = set(risk_mapping.values())
                invalid_values = [val for val in pd.unique(y_actual) if val not in valid_risk_values]
                if invalid_values:
                    return render_template('upload.html', 
                                         error=f"Kolom 'Risk' berisi nilai yang tidak valid: {invalid_values}. Harus salah satu dari {list(risk_mapping.values())}.")
                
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
                    
                    print(f"Confusion Matrix untuk {model_name}:", cm)
                    print(f"Error Rate untuk {model_name}: {error_rate}%")
                    
                    if len(misclassified_idx) > 0:
                        misclassified_df = df_processed.iloc[misclassified_idx][features + ['Risk']].copy()
                        misclassified_df['Predicted'] = [y_pred[i] for i in misclassified_idx]
                        misclassified_df = misclassified_df.head(5)
                        if 'Source' in misclassified_df.columns:
                            misclassified_df['Source'] = misclassified_df['Source'].map({0: 'Asia', 1: 'Muslim'})
                        if 'Asthma_Categorical' in misclassified_df.columns:
                            misclassified_df['Asthma_Categorical'] = misclassified_df['Asthma_Categorical'].map({0: 'Rendah', 1: 'Tinggi'})
                        misclassified[model_name] = misclassified_df.to_dict('records')
                    else:
                        misclassified[model_name] = []
            
                session['misclassified'] = json.dumps(misclassified)
                session['confusion_matrices'] = json.dumps(confusion_matrices)
                session['error_rates'] = json.dumps(error_rates)
                session['labels'] = json.dumps(list(risk_mapping.values()))
            
            start_idx = (page - 1) * per_page
            end_idx = start_idx + per_page
            
            input_data_paginated = input_data[start_idx:end_idx]
            results_paginated = results[start_idx:end_idx]
            
            total_pages = (len(input_data) + per_page - 1) // per_page
            
            if has_risk:
                print("Labels:", list(risk_mapping.values()))
                print("Confusion Matrices:", confusion_matrices)
            
            return render_template('upload.html', 
                                 results=results_paginated, 
                                 feature_selection=feature_selection, 
                                 features=features,
                                 input_data=input_data_paginated, 
                                 misclassified=misclassified,
                                 has_risk=has_risk,
                                 confusion_matrices=confusion_matrices,
                                 error_rates=error_rates,
                                 labels=list(risk_mapping.values()),
                                 page=page,
                                 total_pages=total_pages)
    
    if 'input_data' in session:
        input_data = json.loads(session['input_data'])
        results = json.loads(session['results'])
        feature_selection = session['feature_selection']
        features = session['features']
        has_risk = session['has_risk']
        
        if has_risk:
            misclassified = json.loads(session['misclassified'])
            confusion_matrices = json.loads(session['confusion_matrices'])
            error_rates = json.loads(session['error_rates'])
            labels = json.loads(session['labels'])
        else:
            misclassified = {}
            confusion_matrices = {}
            error_rates = {}
            labels = []
        
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        
        input_data_paginated = input_data[start_idx:end_idx]
        results_paginated = results[start_idx:end_idx]
        
        total_pages = (len(input_data) + per_page - 1) // per_page
        
        return render_template('upload.html', 
                             results=results_paginated, 
                             feature_selection=feature_selection, 
                             features=features,
                             input_data=input_data_paginated, 
                             misclassified=misclassified,
                             has_risk=has_risk,
                             confusion_matrices=confusion_matrices,
                             error_rates=error_rates,
                             labels=labels,
                             page=page,
                             total_pages=total_pages)
    
    return render_template('upload.html', results=None, feature_selection=None, misclassified=None, 
                         has_risk=False, confusion_matrices=None, error_rates=None, labels=None, 
                         input_data=None, page=1, total_pages=1)

if __name__ == '__main__':
    app.run(debug=True)