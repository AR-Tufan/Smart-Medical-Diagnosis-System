import joblib
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def load_trained_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    models = {}
    for name in ['decision_tree', 'random_forest', 'naive_bayes', 'mlp']:
        path = os.path.join(MODEL_DIR, name + '.joblib')
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


def predict_with_models(models: dict, symptoms: list):
    # symptoms -> feature vector mapping is domain-specific
    # For the prototype we expect a numeric feature vector as input
    x = np.array(symptoms).reshape(1, -1)
    out = {}
    for name, model in models.items():
        try:
            pred = model.predict(x)[0]
            proba = None
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(x).tolist()[0]
            out[name] = {'prediction': str(pred), 'probability': proba}
        except Exception as e:
            out[name] = {'error': str(e)}
    return out
