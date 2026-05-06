# ЛР 2, завдання 2.2.1
# SVM з поліноміальним ядром

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

INPUT_FILE = "income_data.txt"
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]


def load_data(path=INPUT_FILE):
    df = pd.read_csv(path, names=COLUMNS, skipinitialspace=True)
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    X_df = df.drop(columns=["income"]).copy()
    for column in X_df.columns:
        if X_df[column].dtype == "object":
            X_df[column] = preprocessing.LabelEncoder().fit_transform(X_df[column])
    y = preprocessing.LabelEncoder().fit_transform(df["income"])
    return X_df.values.astype(float), y, df


def balanced_subset(X, y, n_per_class=1500, random_state=42):
    rng = np.random.default_rng(random_state)
    indexes = []
    for class_value in np.unique(y):
        class_idx = np.where(y == class_value)[0]
        indexes.extend(rng.choice(class_idx, size=min(n_per_class, len(class_idx)), replace=False))
    indexes = np.array(indexes)
    return X[indexes], y[indexes]


X, y, df = load_data()
X, y = balanced_subset(X, y, n_per_class=1500)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=5, stratify=y
)

classifier = make_pipeline(
    StandardScaler(),
    SVC(kernel="poly", degree=8, gamma="scale", random_state=0)
)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

print("SVM з поліноміальним ядром degree=8")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print("\nМатриця помилок:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))
