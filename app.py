# app.py
from flask import Flask, render_template, request, redirect, url_for, flash
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = 'replace-with-a-secure-secret'

# load saved pipeline (from train_model.py)
model = joblib.load('breast_pipeline.joblib')

# list of feature names in the same order as training data
FEATURE_NAMES = [
 'mean radius','mean texture','mean perimeter','mean area','mean smoothness',
 'mean compactness','mean concavity','mean concave points','mean symmetry','mean fractal dimension',
 'radius error','texture error','perimeter error','area error','smoothness error',
 'compactness error','concavity error','concave points error','symmetry error','fractal dimension error',
 'worst radius','worst texture','worst perimeter','worst area','worst smoothness',
 'worst compactness','worst concavity','worst concave points','worst symmetry','worst fractal dimension'
]

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', features=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # collect inputs
        vals = []
        for fname in FEATURE_NAMES:
            s = request.form.get(fname)
            if s is None or s.strip() == '':
                flash(f"Please provide a value for {fname}", "danger")
                return redirect(url_for('index'))
            vals.append(float(s))
        x = np.array(vals).reshape(1, -1)
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0][1]  # probability of class 1 (benign in sklearn's dataset)
        # Map label to text - verify with your dataset's target names if needed
        label_text = "Benign" if pred == 1 else "Malignant"
        return render_template('result.html', label=label_text, prob=round(proba, 4))
    except Exception as e:
        flash(f"Error: {str(e)}", "danger")
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
