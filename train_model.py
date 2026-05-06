from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, "models/model.pkl")

    return model, X_test, y_test