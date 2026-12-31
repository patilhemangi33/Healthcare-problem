import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).with_name("logistic.pkl"), "rb") as f:
    model = pickle.load(f)

# IMPORTANT: these number codes must match the encoding used in your training
# notebook. They assume LabelEncoder (alphabetical order). Change them if not.
CHOICES = {
    "education_level": [("Graduate", 0), ("High school", 1), ("No formal education", 2), ("Postgraduate", 3)],
    "employment_status": [("Employed", 0), ("Retired", 1), ("Student", 2), ("Unemployed", 3)],
    "family_history_diabetes": [("No", 0), ("Yes", 1)],
    "diabetes_stage": [("Gestational", 0), ("No diabetes", 1), ("Pre-diabetes", 2), ("Type 1", 3), ("Type 2", 4)],
}

# name: (label, min, max, step)
NUMBERS = {
    "age": ("Age (years)", 1, 120, 1),
    "bmi": ("BMI (kg/m²)", 10, 80, "any"),
    "waist_to_hip_ratio": ("Waist-to-hip ratio", 0.4, 2, "any"),
    "systolic_bp": ("Systolic BP (mmHg)", 60, 260, "any"),
    "diastolic_bp": ("Diastolic BP (mmHg)", 30, 160, "any"),
    "cholesterol_total": ("Total cholesterol (mg/dL)", 50, 500, "any"),
    "ldl_cholesterol": ("LDL cholesterol (mg/dL)", 10, 400, "any"),
    "triglycerides": ("Triglycerides (mg/dL)", 20, 1000, "any"),
    "glucose_fasting": ("Fasting glucose (mg/dL)", 40, 500, "any"),
    "glucose_postprandial": ("Post-meal glucose (mg/dL)", 40, 700, "any"),
    "insulin_level": ("Insulin level (µU/mL)", 0, 300, "any"),
    "hba1c": ("HbA1c (%)", 3, 20, "any"),
    "diabetes_risk_score": ("Diabetes risk score", 0, 100, "any"),
}

LABELS = {name: spec[0] for name, spec in NUMBERS.items()}
LABELS.update({
    "education_level": "Education level",
    "employment_status": "Employment status",
    "family_history_diabetes": "Family history of diabetes",
    "diabetes_stage": "Diabetes stage",
})

SECTIONS = [
    ("Personal details", ["age", "education_level", "employment_status", "family_history_diabetes"]),
    ("Body and blood pressure", ["bmi", "waist_to_hip_ratio", "systolic_bp", "diastolic_bp"]),
    ("Lab results", ["cholesterol_total", "ldl_cholesterol", "triglycerides", "glucose_fasting",
                     "glucose_postprandial", "insulin_level", "hba1c"]),
    ("Diabetes assessment", ["diabetes_risk_score", "diabetes_stage"]),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes Prediction</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, "Segoe UI", sans-serif; background: #eef5f6; color: #17303a; }
  header { background: linear-gradient(135deg, #0f4c5c, #159a8c); color: #fff; text-align: center; padding: 44px 16px 88px; }
  header h1 { margin: 0 0 8px; font-size: 2rem; }
  header p { margin: 0; opacity: .9; }
  main { max-width: 920px; margin: -56px auto 32px; padding: 0 16px; }
  .card { background: #fff; border-radius: 16px; padding: 24px; margin-bottom: 20px; box-shadow: 0 8px 28px rgba(15,76,92,.12); }
  h2 { margin: 0 0 16px; font-size: 1.05rem; color: #0f4c5c; border-left: 4px solid #ff7a59; padding-left: 10px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
  label { display: block; font-size: .86rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 11px 12px; border: 1px solid #c5d8dc; border-radius: 8px; font: inherit; background: #fbfdfd; }
  input:focus, select:focus { outline: 3px solid rgba(21,154,140,.25); border-color: #159a8c; }
  button { width: 100%; padding: 15px; border: 0; border-radius: 10px; background: #ff7a59; color: #3a1208; font-size: 1.05rem; font-weight: 700; cursor: pointer; }
  button:hover { background: #ff9276; }
  .result { text-align: center; border-top: 6px solid; }
  .positive { border-color: #d1495b; background: #fff3f4; }
  .negative { border-color: #2a9d5b; background: #f1fbf5; }
  .error { border-color: #d98c00; background: #fff8e8; }
  .result strong { display: block; font-size: 1.5rem; margin-bottom: 6px; }
  footer { text-align: center; font-size: .82rem; color: #55707a; padding: 0 16px 28px; }
</style>
</head>
<body>
<header>
  <h1>Diabetes Prediction</h1>
  <p>Enter the patient details to get the model's prediction</p>
</header>
<main>
  {% if error %}
    <div class="card result error" role="alert">{{ error }}</div>
  {% elif result %}
    <div class="card result {{ 'positive' if result.positive else 'negative' }}" role="status">
      <strong>{{ 'Diabetes predicted' if result.positive else 'No diabetes predicted' }}</strong>
      Model probability of diabetes: {{ '%.1f' % result.probability }}%
    </div>
  {% endif %}
  <form method="post" action="/">
    {% for title, fields in sections %}
    <section class="card">
      <h2>{{ title }}</h2>
      <div class="grid">
        {% for name in fields %}
        <div>
          <label for="{{ name }}">{{ labels[name] }}</label>
          {% if name in choices %}
          <select id="{{ name }}" name="{{ name }}" required>
            <option value="">Select</option>
            {% for text, code in choices[name] %}
            <option value="{{ code }}" {{ 'selected' if values.get(name) == code|string }}>{{ text }}</option>
            {% endfor %}
          </select>
          {% else %}
          {% set spec = numbers[name] %}
          <input id="{{ name }}" name="{{ name }}" type="number" required
                 min="{{ spec[1] }}" max="{{ spec[2] }}" step="{{ spec[3] }}" value="{{ values.get(name, '') }}">
          {% endif %}
        </div>
        {% endfor %}
      </div>
    </section>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
</main>
<footer>For learning and demonstration only. This is not a medical diagnosis.</footer>
</body>
</html>"""


def read_form(form):
    row = {}
    for name in model.feature_names_in_:
        value = float(form[name])
        if name in CHOICES:
            valid = value in [code for _, code in CHOICES[name]]
        else:
            valid = math.isfinite(value) and NUMBERS[name][1] <= value <= NUMBERS[name][2]
        if not valid:
            raise ValueError(name)
        row[name] = value
    return pd.DataFrame([row], columns=model.feature_names_in_)


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            data = read_form(request.form)
        except (KeyError, ValueError):
            error = "Please fill in every field with a value in the allowed range."
        else:
            probability = model.predict_proba(data)[0][1]
            result = {"positive": model.predict(data)[0] == 1, "probability": probability * 100}
    return render_template_string(
        PAGE, sections=SECTIONS, labels=LABELS, choices=CHOICES, numbers=NUMBERS,
        values=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))