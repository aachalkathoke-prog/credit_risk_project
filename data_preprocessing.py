import pandas as pd

def load_data(path):
    data = pd.read_csv(path)
    return data

def preprocess_data(data):
    X = data[['age', 'income', 'loan_amount', 'credit_score']]
    y = data['default']
    return X, y