# ЛР 2, завдання 2.4
# Порівняння класифікаторів для набору income_data.txt

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from sklearn import preprocessing
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

INPUT_FILE = "income_data.txt"
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]


def load_income_data(path=INPUT_FILE):
    df = pd.read_csv(path, names=COLUMNS, skipinitialspace=True)
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    X_df = df.drop(columns=["income"]).copy()
    for column in X_df.columns:
        if X_df[column].dtype == "object":
            X_df[column] = preprocessing.LabelEncoder().fit_transform(X_df[column])
    y = preprocessing.LabelEncoder().fit_transform(df["income"])
    return X_df.values.astype(float), y, df


X, y, df = load_income_data()

# Для швидкого порівняння SVM із ядром використовується стратифікована підвибірка 5000 записів.
splitter = StratifiedShuffleSplit(n_splits=1, train_size=5000, random_state=42)
subset_idx, _ = next(splitter.split(X, y))
X = X[subset_idx]
y = y[subset_idx]

X_train, X_validation, Y_train, Y_validation = train_test_split(
    X, y, test_size=0.20, random_state=1, stratify=y
)

models = []
models.append(("LR", make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", max_iter=1000))))
models.append(("LDA", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())))
models.append(("KNN", make_pipeline(StandardScaler(), KNeighborsClassifier())))
models.append(("CART", DecisionTreeClassifier(random_state=1)))
models.append(("NB", GaussianNB()))
models.append(("SVM", make_pipeline(StandardScaler(), SVC(gamma="auto"))))

results = []
names = []
print("Порівняння моделей для income_data.txt")
print("Алгоритм | CV accuracy mean/std | Accuracy | Precision | Recall | F1")

best_name = None
best_cv = -1

for name, model in models:
    kfold = StratifiedKFold(n_splits=5, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring="accuracy")
    results.append(cv_results)
    names.append(name)

    model.fit(X_train, Y_train)
    predictions = model.predict(X_validation)
    accuracy = accuracy_score(Y_validation, predictions)
    precision = precision_score(Y_validation, predictions, average="weighted", zero_division=0)
    recall = recall_score(Y_validation, predictions, average="weighted", zero_division=0)
    f1 = f1_score(Y_validation, predictions, average="weighted", zero_division=0)

    if cv_results.mean() > best_cv:
        best_cv = cv_results.mean()
        best_name = name

    print(f"{name:4s} | {cv_results.mean():.4f}/{cv_results.std():.4f} | {accuracy:.4f} | {precision:.4f} | {recall:.4f} | {f1:.4f}")

plt.figure(figsize=(8, 5))
plt.boxplot(results, tick_labels=names)
plt.title("Algorithm Comparison for income_data")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig("figures/task_4_algorithm_comparison.png", dpi=200)
plt.close()

print("\nНайкращий алгоритм за середньою CV accuracy:", best_name)
