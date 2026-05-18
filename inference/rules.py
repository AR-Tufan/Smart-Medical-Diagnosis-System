"""
Simple rule-based expert system using forward chaining.
Rules are defined as tuples: (conditions_set, diagnosis, confidence)
"""
RULES = [
    (set(['fever', 'cough', 'fatigue']), 'flu', 0.9),
    (set(['cough', 'sneezing', 'runny_nose']), 'cold', 0.85),
    (set(['thirst', 'frequent_urination']), 'diabetes', 0.95),
    (set(['chest_pain', 'shortness_of_breath']), 'heart_disease', 0.98)
]


def apply_rule_based(symptoms: list):
    symptoms_set = set(symptoms)
    matches = []
    for conds, disease, conf in RULES:
        if conds.issubset(symptoms_set):
            matches.append({'disease': disease, 'confidence': conf, 'matched': list(conds)})
    if not matches:
        # try partial matches
        for conds, disease, conf in RULES:
            inter = conds.intersection(symptoms_set)
            if inter:
                score = conf * (len(inter) / len(conds))
                matches.append({'disease': disease, 'confidence': round(score, 3), 'matched': list(inter)})
    matches.sort(key=lambda x: x['confidence'], reverse=True)
    return matches
