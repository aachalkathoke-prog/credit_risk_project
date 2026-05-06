from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    return accuracy, cm