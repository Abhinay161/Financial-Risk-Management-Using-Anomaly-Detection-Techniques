from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import json
import os

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from scipy.stats import zscore

import folium
from folium.plugins import HeatMap

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ UNIVERSAL JSON FIX
def convert(o):
    if isinstance(o, (np.integer)):
        return int(o)
    if isinstance(o, (np.floating)):
        return float(o)
    return str(o)

@app.route('/', methods=['GET', 'POST'])
def index():

    results = stats = chart_data = None
    line_chart_data = top_fraud_table = None
    scatter_data = hist_values = None
    location_data = None
    map_file = None
    risk_simple = fraud_simple = kpi = None

    if request.method == 'POST':
        file = request.files.get('file')

        if file:
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(file_path)

            try:
                df = pd.read_csv(file_path)

                required_cols = ['amount','date','location','merchant_category','device_used','person_name']
                for col in required_cols:
                    if col not in df.columns:
                        return f"Missing column: {col}"

                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                df = df.dropna(subset=['date'])

                # -------------------------
                # STATISTICS
                # -------------------------
                stats = {
                    "mean": float(df['amount'].mean()),
                    "median": float(df['amount'].median()),
                    "mode": float(df['amount'].mode()[0]),
                    "variance": float(df['amount'].var()),
                    "std": float(df['amount'].std()),
                    "range": float(df['amount'].max() - df['amount'].min()),
                    "skewness": float(df['amount'].skew()),
                    "kurtosis": float(df['amount'].kurt())
                }

                # -------------------------
                # ANOMALY DETECTION
                # -------------------------
                df['z_score'] = zscore(df['amount'])
                df['z_anomaly'] = (abs(df['z_score']) > 3).astype(int)

                Q1 = df['amount'].quantile(0.25)
                Q3 = df['amount'].quantile(0.75)
                IQR = Q3 - Q1

                df['iqr_anomaly'] = ((df['amount'] < (Q1 - 1.5*IQR)) |
                                     (df['amount'] > (Q3 + 1.5*IQR))).astype(int)

                X = pd.get_dummies(df[['amount','merchant_category','location','device_used']], drop_first=True)

                iso = IsolationForest(contamination=0.05, random_state=42)
                df['iso_anomaly'] = (iso.fit_predict(X) == -1).astype(int)

                lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
                df['lof_anomaly'] = (lof.fit_predict(X) == -1).astype(int)

                # -------------------------
                # RISK SCORE
                # -------------------------
                df['risk_score'] = (
                    df['z_anomaly'] +
                    df['iqr_anomaly'] +
                    df['iso_anomaly'] +
                    df['lof_anomaly']
                ) * 25

                df['fraud_probability'] = df['risk_score'] / 100

                # -------------------------
                # RISK
                # -------------------------
                low = int(len(df[df['risk_score'] <= 40]))
                medium = int(len(df[(df['risk_score'] > 40) & (df['risk_score'] <= 70)]))
                high = int(len(df[df['risk_score'] > 70]))

                risk_simple = json.dumps({
                    "labels": ["Low", "Medium", "High"],
                    "values": [low, medium, high]
                }, default=convert)

                fp = df['fraud_probability'] * 100

                b1 = int(len(fp[fp <= 20]))
                b2 = int(len(fp[(fp > 20) & (fp <= 50)]))
                b3 = int(len(fp[(fp > 50) & (fp <= 80)]))
                b4 = int(len(fp[fp > 80]))

                fraud_simple = json.dumps({
                    "labels": ["0-20%", "20-50%", "50-80%", "80-100%"],
                    "values": [b1, b2, b3, b4]
                }, default=convert)

                kpi = {
                    "avg_risk": float(round(df['risk_score'].mean(),2)),
                    "max_risk": int(df['risk_score'].max()),
                    "high_risk_count": high,
                    "avg_fraud": float(round(df['fraud_probability'].mean()*100,2))
                }

                # -------------------------
                # TIME TREND
                # -------------------------
                daily = df.groupby(df['date'].dt.date)['amount'].sum()

                line_chart_data = json.dumps({
                    "labels": [str(x) for x in daily.index],
                    "values": [float(x) for x in daily.values]
                }, default=convert)

                # -------------------------
                # MODEL COMPARISON
                # -------------------------
                chart_data = json.dumps({
                    "labels": ["Z","IQR","ISO","LOF"],
                    "values": [
                        int(df['z_anomaly'].sum()),
                        int(df['iqr_anomaly'].sum()),
                        int(df['iso_anomaly'].sum()),
                        int(df['lof_anomaly'].sum())
                    ]
                }, default=convert)

                # -------------------------
                # CHART DATA
                # -------------------------
                scatter_data = json.dumps({
                    "x": list(map(int, range(len(df)))),
                    "y": list(map(float, df['amount']))
                }, default=convert)

                hist_values = list(map(float, df['amount']))

                location_counts = df['location'].value_counts()
                location_data = json.dumps({
                    "labels": list(map(str, location_counts.index)),
                    "values": list(map(int, location_counts.values))
                }, default=convert)

                # -------------------------
                # MAP
                # -------------------------
                coords = {
                    "Hyderabad":(17.38,78.48),
                    "Mumbai":(19.07,72.87),
                    "Delhi":(28.70,77.10),
                    "Bangalore":(12.97,77.59)
                }

                m = folium.Map(location=[20,0], zoom_start=2)
                heat_data = []

                for _, row in df.iterrows():
                    if row['location'] in coords:
                        lat, lon = coords[row['location']]
                        heat_data.append([lat, lon])

                        folium.CircleMarker(
                            [lat, lon],
                            radius=6,
                            color="red" if row['risk_score'] > 70 else "green",
                            fill=True,
                            popup=f"{row['person_name']} | ₹{row['amount']} | Risk: {row['risk_score']}%"
                        ).add_to(m)

                HeatMap(heat_data).add_to(m)

                os.makedirs("static", exist_ok=True)
                m.save("static/map.html")
                map_file = True

                results = df.head(20).to_html()
                top_fraud_table = df.sort_values(by='fraud_probability', ascending=False)\
                    [['person_name','amount','fraud_probability']].head(10).to_html()

            except Exception as e:
                return f"Error: {str(e)}"

    return render_template("dashboard.html",
        results=results,
        stats=stats,
        chart_data=chart_data,
        line_chart_data=line_chart_data,
        scatter_data=scatter_data,
        hist_values=json.dumps(hist_values, default=convert),
        location_data=location_data,
        map_file=map_file,
        top_fraud_table=top_fraud_table,
        risk_simple=risk_simple,
        fraud_simple=fraud_simple,
        kpi=kpi
    )

if __name__ == '__main__':
    app.run(debug=True)