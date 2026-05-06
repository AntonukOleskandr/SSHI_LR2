# ЛР 2, завдання 2.3
# Порівняння класифікаторів на наборі Iris

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from pandas.plotting import scatter_matrix
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

iris_dataset = load_iris()
print("Ключі iris_dataset:\n{}".format(iris_dataset.keys()))
print("\nПочаток опису набору даних:")
print(iris_dataset["DESCR"][:500] + "\n...")
print("Назви відповідей: {}".format(iris_dataset["target_names"]))
print("Назви ознак:\n{}".format(iris_dataset["feature_names"]))
print("Тип масиву data: {}".format(type(iris_dataset["data"])))
print("Форма масиву data: {}".format(iris_dataset["data"].shape))
print("Перші 5 рядків data:\n{}".format(iris_dataset["data"][:5]))
print("Тип масиву target: {}".format(type(iris_dataset["target"])))
print("Відповіді:\n{}".format(iris_dataset["target"]))

# DataFrame для дослідження та візуалізації
feature_names = ["sepal-length", "sepal-width", "petal-length", "petal-width"]
dataset = pd.DataFrame(iris_dataset.data, columns=feature_names)
dataset["class"] = iris_dataset.target_names[iris_dataset.target]

print("\nShape датасету:", dataset.shape)
print("\nПерші 20 рядків:")
print(dataset.head(20))
print("\nСтатистичне зведення:")
print(dataset.describe())
print("\nРозподіл за класами:")
print(dataset.groupby("class").size())

# Одновимірні графіки
dataset[feature_names].plot(kind="box", subplots=True, layout=(2, 2), sharex=False, sharey=False, figsize=(8, 6))
plt.suptitle("Boxplot ознак Iris")
plt.tight_layout()
plt.savefig("figures/task_3_boxplot.png", dpi=200)
plt.close()

fig = dataset[feature_names].hist(figsize=(8, 6))
plt.suptitle("Гістограми ознак Iris")
plt.tight_layout()
plt.savefig("figures/task_3_hist.png", dpi=200)
plt.close()

# Багатовимірний графік
scatter_matrix(dataset[feature_names], figsize=(9, 9))
plt.suptitle("Матриця діаграм розсіювання Iris")
plt.tight_layout()
plt.savefig("figures/task_3_scatter_matrix.png", dpi=200)
plt.close()

array = dataset.values
X = array[:, 0:4].astype(float)
Y = array[:, 4]

X_train, X_validation, Y_train, Y_validation = train_test_split(
    X, Y, test_size=0.20, random_state=1, stratify=Y
)

models = []
models.append(("LR", LogisticRegression(solver="lbfgs", max_iter=1000)))
models.append(("LDA", LinearDiscriminantAnalysis()))
models.append(("KNN", KNeighborsClassifier()))
models.append(("CART", DecisionTreeClassifier(random_state=1)))
models.append(("NB", GaussianNB()))
models.append(("SVM", SVC(gamma="auto")))

results = []
names = []
best_name = None
best_score = -1
best_model = None

print("\nПорівняння моделей за 10-fold cross-validation:")
for name, model in models:
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring="accuracy")
    results.append(cv_results)
    names.append(name)
    mean_score = cv_results.mean()
    if mean_score > best_score:
        best_score = mean_score
        best_name = name
        best_model = model
    print("%s: %.4f (%.4f)" % (name, mean_score, cv_results.std()))

plt.figure(figsize=(8, 5))
plt.boxplot(results, tick_labels=names)
plt.title("Algorithm Comparison")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig("figures/task_3_algorithm_comparison.png", dpi=200)
plt.close()

print("\nНайкраща модель:", best_name)
best_model.fit(X_train, Y_train)
predictions = best_model.predict(X_validation)

print("\nОцінка на контрольній вибірці:")
print("Accuracy:", accuracy_score(Y_validation, predictions))
print("Confusion matrix:")
print(confusion_matrix(Y_validation, predictions))
print("Classification report:")
print(classification_report(Y_validation, predictions, zero_division=0))

X_new = np.array([[5, 2.9, 1, 0.2]])
print("Форма масиву X_new: {}".format(X_new.shape))
prediction = best_model.predict(X_new)
print("Прогноз: {}".format(prediction))
