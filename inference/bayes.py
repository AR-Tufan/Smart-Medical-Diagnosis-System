"""
Bayesian probability computations for diagnosis.
"""
from collections import defaultdict
import math

# For prototype, prior and likelihood tables are small and illustrative.
PRIOR = {
    'flu': 0.05,
    'cold': 0.1,
    'diabetes': 0.02,
    'heart_disease': 0.03
}

# Likelihood P(symptom|disease): map disease -> symptom -> prob
LIKELIHOOD = {
    'flu': {'fever': 0.8, 'cough': 0.7, 'fatigue': 0.6},
    'cold': {'cough': 0.6, 'sneezing': 0.8, 'runny_nose': 0.7},
    'diabetes': {'thirst': 0.7, 'fatigue': 0.4},
    'heart_disease': {'chest_pain': 0.8, 'shortness_of_breath': 0.7}
}


def compute_posterior(symptoms: list):
    # Naive Bayes style assuming symptom independence
    post = {}
    evidence = 0.0
    # compute unnormalized posteriors
    unnorm = {}
    for d, p_d in PRIOR.items():
        like = 1.0
        for s in symptoms:
            like *= LIKELIHOOD.get(d, {}).get(s, 0.01)
        unnorm[d] = p_d * like
        evidence += unnorm[d]
    if evidence == 0:
        # avoid div by zero
        for d in unnorm:
            post[d] = 0.0
        return post
    for d, val in unnorm.items():
        post[d] = val / evidence
    return post
