# AI Medical Expert System (Final Year Project)

This project implements a prototype AI-based expert system for medical diagnosis combining rule-based reasoning, Bayesian inference, search algorithms, and machine learning models.

## Project Structure
- `app.py` - Flask application entrypoint
- `ml/` - ML training, models, and evaluation utilities
- `inference/` - Bayes and rule-based modules
- `search/` - A* and Best-First search implementations
- `templates/` - HTML templates
- `static/` - CSS and images
- `data/` - Place datasets and the SQLite DB here

## Installation
1. Create a virtualenv: `python -m venv venv`
2. Activate it: `venv\\Scripts\\activate` (Windows)
3. Install: `pip install -r requirements.txt`

## Datasets
Place CSVs into the `data/` folder. Recommended datasets and links:

- Heart Disease (UCI): https://archive.ics.uci.edu/dataset/45/heart+disease
- Diabetes (Kaggle): https://www.kaggle.com/datasets/mathchi/diabetes-data-set
- Symptom-Disease (Kaggle): https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset

## Training
Run `python -m ml.train_models` after placing `dataset.csv` in `data/`.

## Run
Start the app: `python app.py` and open `http://127.0.0.1:5000/`.

## Report
Full project report is in `docs/report.md` which includes chapters, methodology, and ethics discussion.
