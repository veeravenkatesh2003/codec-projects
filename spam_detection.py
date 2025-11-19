import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

def load_data():
    data = pd.read_csv("spam.csv", encoding="latin-1")
    data = data.iloc[:, :2]
    data.columns = ["label", "message"]
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    return data

def preprocess_and_split(data):
    X = data["message"]
    y = data["label"]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_transformed = vectorizer.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_transformed, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test, vectorizer

def train_naive_bayes(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

def train_svm(X_train, y_train):
    model = LinearSVC()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    return accuracy, report, matrix

def plot_confusion_matrix(matrix, title):
    plt.imshow(matrix, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Ham", "Spam"])
    plt.yticks(tick_marks, ["Ham", "Spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

def predict_single_email(model, vectorizer, text):
    transformed_text = vectorizer.transform([text])
    prediction = model.predict(transformed_text)
    return "Spam" if prediction[0] == 1 else "Ham"

def main():
    data = load_data()
    X_train, X_test, y_train, y_test, vectorizer = preprocess_and_split(data)

    nb_model = train_naive_bayes(X_train, y_train)
    svm_model = train_svm(X_train, y_train)

    nb_accuracy, nb_report, nb_matrix = evaluate_model(nb_model, X_test, y_test)
    svm_accuracy, svm_report, svm_matrix = evaluate_model(svm_model, X_test, y_test)

    print("Naive Bayes Accuracy:", nb_accuracy)
    print(nb_report)
    print(nb_matrix)

    print("\nSVM Accuracy:", svm_accuracy)
    print(svm_report)
    print(svm_matrix)

    plot_confusion_matrix(nb_matrix, "Naive Bayes Confusion Matrix")
    plot_confusion_matrix(svm_matrix, "SVM Confusion Matrix")

    sample_email = "Congratulations! You won a free lottery. Claim now!"
    result = predict_single_email(svm_model, vectorizer, sample_email)
    print("Prediction for sample email:", result)

main()
