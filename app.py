from flask import Flask, render_template, request, jsonify, send_file
from ml.models import load_trained_models, predict_with_models
from inference.bayes import compute_posterior
from inference.rules import apply_rule_based
from search.search_algorithms import best_first_search, a_star_search
from database import init_db, save_diagnosis, get_history
import json, os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev'

DATA_FOLDER = os.path.join(os.path.dirname(__file__), 'data')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    symptoms = data.get('symptoms', [])
    # Rule-based
    rules_res = apply_rule_based(symptoms)
    # Bayesian
    bayes_res = compute_posterior(symptoms)
    # ML models
    models = load_trained_models()
    ml_res = predict_with_models(models, symptoms)
    # Save to DB
    record_id = save_diagnosis({'symptoms': symptoms, 'rules': rules_res, 'bayes': bayes_res, 'ml': ml_res})
    return jsonify({'id': record_id, 'rules': rules_res, 'bayes': bayes_res, 'ml': ml_res})


@app.route('/history')
def history():
    records = get_history()
    return jsonify(records)


if __name__ == '__main__':
    init_db()
    app.run(debug=True)
