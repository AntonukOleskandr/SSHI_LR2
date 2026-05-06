# ЛР 2, завдання 2.1
# Класифікація доходу за допомогою лінійного SVM

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

INPUT_FILE = "income_data.txt"
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]


def load_income_data(path: str = INPUT_FILE):
    df = pd.read_csv(path, names=COLUMNS, skipinitialspace=True)
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)

    X_df = df.drop(columns=["income"]).copy()
    feature_encoders = {}

    for column in X_df.columns:
        if X_df[column].dtype == "object":
            encoder = preprocessing.LabelEncoder()
            X_df[column] = encoder.fit_transform(X_df[column])
            feature_encoders[column] = encoder

    target_encoder = preprocessing.LabelEncoder()
    y = target_encoder.fit_transform(df["income"])
    X = X_df.values.astype(float)
    return X, y, X_df.columns.tolist(), feature_encoders, target_encoder, df


def encode_input(input_data, columns, feature_encoders):
    encoded = []
    for column, value in zip(columns, input_data):
        if column in feature_encoders:
            encoded.append(feature_encoders[column].transform([value])[0])
        else:
            encoded.append(float(value))
    return np.array(encoded, dtype=float).reshape(1, -1)


X, y, columns, feature_encoders, target_encoder, df = load_income_data()

print("Кількість записів після очищення:", len(df))
print("Розподіл класів:")
print(df["income"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=5, stratify=y
)

classifier = make_pipeline(
    StandardScaler(),
    LinearSVC(random_state=0, max_iter=10000, dual="auto")
)
classifier.fit(X_train, y_train)
y_test_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_test_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)

print("\nПоказники якості LinearSVC:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=5)
# Для швидкого перерахунку F1 використовується стратифікована підвибірка.
rng = np.random.default_rng(55)
subset_idx = []
for class_value in np.unique(y):
    class_idx = np.where(y == class_value)[0]
    subset_idx.extend(rng.choice(class_idx, size=min(3000, len(class_idx)), replace=False))
subset_idx = np.array(subset_idx)
cv_f1 = cross_val_score(classifier, X[subset_idx], y[subset_idx], cv=cv, scoring="f1_weighted")
print(f"Середня F1 за 3-fold cross-validation: {cv_f1.mean():.4f}")

print("\nМатриця помилок:")
print(confusion_matrix(y_test, y_test_pred))
print("\nClassification report:")
print(classification_report(y_test, y_test_pred, target_names=target_encoder.classes_, zero_division=0))

input_data = [
    "37", "Private", "215646", "HS-grad", "9", "Never-married",
    "Handlers-cleaners", "Not-in-family", "White", "Male",
    "0", "0", "40", "United-States"
]

input_data_encoded = encode_input(input_data, columns, feature_encoders)
predicted_class = classifier.predict(input_data_encoded)
print("\nТестова точка:", input_data)
print("Передбачений клас:", target_encoder.inverse_transform(predicted_class)[0])
