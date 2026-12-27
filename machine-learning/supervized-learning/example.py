import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
X = iris.data
y = iris.target

print("Features:")
print(X[:5])

print("\nTarget:")
print(y[:5])

print("\nFlower Names:")
print(iris.target_names)

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", x_train.shape)
print("Testing Data:", x_test.shape)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(x_train, y_train)

print("\nModel Training is completed.")
y_pred = model.predict(x_test)

print("\nActual Values:")
print(y_test)

print("\nPredicted Values:")
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

new_flower = [[5.1, 3.5, 1.4, 0.2]]

predict_new_flower = model.predict(new_flower)

print("\nNew Flower Prediction:")
print(iris.target_names[predict_new_flower[0]])


