import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

df = pd.read_csv("Data\P5_student_dataS2025.csv")
X = df[['bill_length_mm', 'bill_depth_mm']].to_numpy()

# m = number of samples, n = number of features
m, n = X.shape
K = 2

#standarizing data
means = X.mean(axis=0)
stds = X.std(axis=0)
X_scaled = (X - means)/stds

# Euclidean distance between two points in 2D
def dist(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


# Assign each data point to the nearest centroid
def assign_centroids(X, c, m, mu, centroids):
    for i in range(m):
        dist1 = dist(X[i, 0], X[i, 1], centroids[0, 0], centroids[0, 1])
        dist2 = dist(X[i, 0], X[i, 1], centroids[1, 0], centroids[1, 1])
        if dist1 < dist2:
            c[i] = 1
            mu[i] = centroids[0]
        else:
            c[i] = 2
            mu[i] = centroids[1]
    return mu, c


# Cost function J (average distance to assigned centroid)
def J(X, centroids, c, m):
    distance = 0
    for j in range(m):
        idx = int(c[j]) - 1
        distance += dist(X[j, 0], X[j, 1], centroids[idx, 0], centroids[idx, 1])
    return distance/m

# Update centroids based on current cluster assignments
def find_new_centroids(X, m, n, K, centroids, c):
    temp_centroids = np.zeros((K, n))
    for k in range(K):
        i = X[c == k + 1]
        if len(i) > 0:
            temp_centroids[k] = i.mean(axis=0)
    return temp_centroids
    
standardized_results = []


for run in range(1, 6):
    x1 = random.uniform(X_scaled[:, 0].min(), X_scaled[:, 0].max())
    x2 = random.uniform(X_scaled[:, 0].min(), X_scaled[:, 0].max())
    y1 = random.uniform(X_scaled[:, 1].min(), X_scaled[:, 1].max())
    y2 = random.uniform(X_scaled[:, 1].min(), X_scaled[:, 1].max())
    
    centroids = np.array([[x1, y1], [x2, y2]])
    initial_centroids_std = centroids.copy()

    c = np.zeros(m)
    mu = np.zeros((m, n))
    prev_J = None
    tolerance = 0.00001


    while True:
        mu, c = assign_centroids(X_scaled, c, m, mu, centroids)
        new_J = J(X_scaled, centroids, c, m)
        
        if (prev_J is not None) and (abs(prev_J - new_J) < tolerance):
            break
        centroids = find_new_centroids(X_scaled, m, n, K, centroids, c)
        prev_J = new_J
      
        
    initial_centroids_orig = (initial_centroids_std*stds) + means
    final_centroids_orig = (centroids*stds) + means

    standardized_results.append({
        "run" : run,
        "initial_centroids" : initial_centroids_orig,
        "final_centroids" : final_centroids_orig,
        "J_value" : new_J,
        "labels" : c.copy()
    })


# Printing and plot using original data
for result in standardized_results:
    run = result["run"]
    init = result["initial_centroids"]
    final = result["final_centroids"]
    J_val = result["J_value"]
    labels = result["labels"]

    print(f"\n*RUN {run}*")
    print(f"Initial Centroids: \n{init}")
    print(f"Final Centroids: \n{final}")
    print(f"J Value: {J_val:.10f}")

    cluster_1 = X[labels == 1]
    cluster_2 = X[labels == 2]
    
    plt.scatter(cluster_1[:, 0], cluster_1[:, 1], color='red', alpha=0.5, label='Cluster 1')
    plt.scatter(cluster_2[:, 0], cluster_2[:, 1], color='blue', alpha=0.5, label='Cluster 2')
    plt.scatter(init[:, 0], init[:, 1], color='black', marker='x', s=100, label='Initial Centroids')
    plt.scatter(final[:, 0], final[:, 1], color='green', marker='o', s=100, label='Final Centroids')

    plt.title(f'Run {run}: K-Means on Standardized Bill Data')
    plt.xlabel('Bill Length (mm)')
    plt.ylabel('Bill Depth (mm)')
    
    plt.grid(True)
    plt.legend() 
    plt.show()
    
    