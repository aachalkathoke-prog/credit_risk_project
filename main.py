from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train
from src.evaluate_model import evaluate

def main():
    data = load_data("data/data.csv")
    X, y = preprocess_data(data)

    model, X_test, y_test = train(X, y)
    accuracy, cm = evaluate(model, X_test, y_test)

    print("Accuracy:", accuracy)
    print("Confusion Matrix:\n", cm)

if __name__ == "__main__":
    main()