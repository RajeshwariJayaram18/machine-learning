import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

iris = load_iris()
X = iris.data

print("Features:")
print(X[:5])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

model.fit(X_scaled)

print("\nModel Training is completed")

y_pred = model.predict(X_scaled)

print("\nCluster Predictions:")
print(y_pred)

print("\nCluster Centers:")
print(model.cluster_centers_)

score = silhouette_score(X_scaled, y_pred)

print("\nSilhouette Score:", score)

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=y_pred,
    cmap="viridis"
)

plt.xlabel("Sepal Length (Scaled)")
plt.ylabel("Sepal Width (Scaled)")
plt.title("K-Means Clustering - Iris Dataset")

plt.show()

new_flower = [[5.1, 3.5, 1.4, 0.2]]

new_flower_scaled = scaler.transform(new_flower)

prediction = model.predict(new_flower_scaled)

print("\nNew Flower Cluster:")
print("Cluster:", prediction[0])