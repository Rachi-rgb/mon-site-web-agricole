"""
AgriDecision - Dashboard Web
Lancer avec : python app.py
Puis ouvrir : http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import json
import os

app = Flask(__name__)

# ── Chargement des modèles ────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

try:
    clf           = joblib.load(os.path.join(MODELS_DIR, 'model_classification_vf.pkl'))
    reg_rendement = joblib.load(os.path.join(MODELS_DIR, 'model_rendement_vf.pkl'))
    reg_quantite  = joblib.load(os.path.join(MODELS_DIR, 'model_quantite_vf.pkl'))
    reg_prix_vente = joblib.load(os.path.join(MODELS_DIR, 'model_prix_vf.pkl'))
    scaler        = joblib.load(os.path.join(MODELS_DIR, 'scaler_vf.pkl'))
    le            = joblib.load(os.path.join(MODELS_DIR, 'label_encoder_vf.pkl'))
    MODELS_OK = True
    print("✅ Modèles chargés")
except Exception as e:
    MODELS_OK = False
    print(f"⚠️  Modèles non trouvés : {e}")

# ── Chargement du dataset ─────────────────────────────────────────────────────
try:
    df = pd.read_csv(os.path.join(BASE_DIR, 'dataset_cultures_4_complet.csv'))
    DATA_OK = True
    print("✅ Dataset chargé")
except:
    DATA_OK = False
    df = pd.DataFrame()

CULTURE_INFO = {
    "pomme":       {"icon": "🍎", "region": "Europe",  "color": "#e74c3c"},
    "mais":        {"icon": "🌽", "region": "Europe",  "color": "#f39c12"},
    "orange":      {"icon": "🍊", "region": "Afrique", "color": "#e67e22"},
    "pois_chiche": {"icon": "🟤 ", "region": "Afrique", "color": "#9b59b6"},
}

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    stats = {}
    if DATA_OK:
        stats = {
            'total':    len(df),
            'cultures': int(df['culture'].nunique()),
            'regions':  int(df['region'].nunique()),
            'rend_moy': round(float(df['rendement_kg_ha'].mean()), 0),
        }
    return render_template('dashboard.html', stats=stats, models_ok=MODELS_OK)

@app.route('/prediction')
def prediction():
    return render_template('prediction.html', models_ok=MODELS_OK)

@app.route('/cultures')
def cultures():
    cultures_stats = {}
    if DATA_OK:
        for c in df['culture'].unique():
            sub = df[df['culture'] == c]
            cultures_stats[c] = {
                'rendement_moy': round(float(sub['rendement_kg_ha'].mean()), 0),
                'quantite_moy':  round(float(sub['quantite_tonnes'].mean()), 2),
                'superficie_moy': round(float(sub['superficie_ha'].mean()), 2),
                'icon':   CULTURE_INFO.get(c, {}).get('icon', '🌿'),
                'region': CULTURE_INFO.get(c, {}).get('region', ''),
                'color':  CULTURE_INFO.get(c, {}).get('color', '#2ecc71'),
            }
    return render_template('cultures.html', cultures_stats=cultures_stats)

# ── API JSON ──────────────────────────────────────────────────────────────────

@app.route('/api/chart/rendement')
def chart_rendement():
    if not DATA_OK:
        return jsonify({})
    g = df.groupby('culture')['rendement_kg_ha'].mean().round(0)
    return jsonify({'labels': list(g.index), 'values': list(g.values),
                    'colors': [CULTURE_INFO.get(c, {}).get('color', '#2ecc71') for c in g.index]})

@app.route('/api/chart/quantite')
def chart_quantite():
    if not DATA_OK:
        return jsonify({})
    g = df.groupby('culture')['quantite_tonnes'].mean().round(2)
    return jsonify({'labels': list(g.index), 'values': list(g.values),
                    'colors': [CULTURE_INFO.get(c, {}).get('color', '#2ecc71') for c in g.index]})

@app.route('/api/chart/distribution')
def chart_distribution():
    if not DATA_OK:
        return jsonify({})
    result = {}
    for col in ['temperature', 'pH', 'pluviometrie', 'humidite']:
        result[col] = {}
        for c in df['culture'].unique():
            vals = df[df['culture'] == c][col].tolist()
            result[col][c] = vals[:100]  # 100 points par culture
    return jsonify(result)

@app.route('/api/chart/correlation')
def chart_correlation():
    if not DATA_OK:
        return jsonify({})
    cols = ['N', 'P', 'K', 'pH', 'nature_sol', 'temperature', 'humidite', 'pluviometrie', 'rendement_kg_ha', 'superficie_ha']
    corr = df[cols].corr().round(2)
    return jsonify({'labels': cols, 'matrix': corr.values.tolist()})

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if not MODELS_OK:
        return jsonify({'error': 'Modèles non chargés'}), 503
    data = request.get_json()
    try:
        # Encodage de nature_sol en valeur numérique
        nature_sol_map = {
            'argileux': 0, 'sableux': 1, 'limoneux': 2, 'loess': 3, 
            'calcaire': 4, 'tourbeux': 5, 'humifere': 6, 'laterite': 7
        }
        nature_sol_val = data.get('nature_sol', '')
        if isinstance(nature_sol_val, str):
            nature_sol_num = nature_sol_map.get(nature_sol_val.lower().strip(), 2)  # default limoneux
        else:
            nature_sol_num = float(nature_sol_val) if nature_sol_val else 2
        
        # Encodage de la région (Europe = 0, Afrique = 1)
        region_val = data.get('region', '').lower() if data.get('region') else 'europe'
        region_num = 0 if 'europe' in region_val else 1
        
        superficie = float(data['superficie'])
        
        # Les 13 features attendues par le modèle
        # Ordre: N, P, K, pH, nature_sol, temperature, humidite, pluviometrie, 
        #        superficie, region, N*P, N*K, P*K (features polynomiales)
        n_val = float(data['N'])
        p_val = float(data['P'])
        k_val = float(data['K'])
        
        features = np.array([[
            n_val, p_val, k_val,
            float(data['pH']), nature_sol_num, 
            float(data['temperature']), float(data['humidite']), float(data['pluviometrie']),
            superficie, region_num,
            n_val * p_val, n_val * k_val, p_val * k_val  # Interactions
        ]])
        
        fs = scaler.transform(features)
        culture  = le.inverse_transform(clf.predict(fs))[0]
        probas   = {le.classes_[i]: round(float(p)*100, 1) for i, p in enumerate(clf.predict_proba(fs)[0])}
        rend     = round(float(reg_rendement.predict(fs)[0]), 0)
        qte      = round(float(reg_quantite.predict(fs)[0]) * superficie, 2)
        prix_vente = round(float(reg_prix_vente.predict(fs)[0]) * qte, 2)
        return jsonify({
            'culture': culture,
            'icon': CULTURE_INFO.get(culture, {}).get('icon', '🌿'),
            'region': CULTURE_INFO.get(culture, {}).get('region', ''),
            'color': CULTURE_INFO.get(culture, {}).get('color', '#2ecc71'),
            'rendement': rend,
            'quantite': qte,
            'probabilites': probas,
            'prix_vente_euros': prix_vente,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n🌾 AgriDecision Dashboard")
    print("=" * 35)
    print("👉 Ouvre : http://localhost:5000")
    print("=" * 35)
    app.run(debug=True, port=5000)
