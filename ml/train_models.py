"""
Train ML models on provided dataset CSV files placed in data/.
The script expects a CSV with features and a target column named 'target'.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import joblib


DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset(csv_name='dataset.csv'):
    path = os.path.join(DATA_DIR, csv_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}. Place CSV into data/ and name dataset.csv")
    df = pd.read_csv(path)
    return df


def preprocess(df, target='target'):
    df = df.copy()
    df = df.dropna()
    y = df[target]
    X = df.drop(columns=[target])
    # simple encoding for categorical
    X = pd.get_dummies(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler


def train_and_save():
    df = load_dataset()
    X, y, scaler = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    dt = DecisionTreeClassifier(random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    nb = GaussianNB()
    mlp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=42)

    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    nb.fit(X_train, y_train)
    mlp.fit(X_train, y_train)

    print('DT report:\n', classification_report(y_test, dt.predict(X_test)))
    print('RF report:\n', classification_report(y_test, rf.predict(X_test)))
    print('NB report:\n', classification_report(y_test, nb.predict(X_test)))
    print('MLP report:\n', classification_report(y_test, mlp.predict(X_test)))

    joblib.dump(dt, os.path.join(MODEL_DIR, 'decision_tree.joblib'))
    joblib.dump(rf, os.path.join(MODEL_DIR, 'random_forest.joblib'))
    joblib.dump(nb, os.path.join(MODEL_DIR, 'naive_bayes.joblib'))
    joblib.dump(mlp, os.path.join(MODEL_DIR, 'mlp.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))


if __name__ == '__main__':
    train_and_save()
