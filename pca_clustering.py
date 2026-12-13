# 100% claude generated experiments. Not included in the final report
# PCA (3 components) on the clean digits, then KMeans clustering in that 3D space
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, metrics
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

digits = datasets.load_digits()
images = digits.images
labels = digits.target

# flatten 8x8 images to 64 features
X = images.reshape(len(images), -1)

# PCA down to 3 components
pca = PCA(n_components=3, random_state=0)
X_pca = pca.fit_transform(X)
print("Explained variance ratio per component:", pca.explained_variance_ratio_)
print("Total explained variance:", pca.explained_variance_ratio_.sum())

# cluster in the 3 component space, one cluster per digit
n_clusters = 10
kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
clusters = kmeans.fit_predict(X_pca)

# how well do the clusters line up with the real digits?
print("Adjusted Rand Index:", metrics.adjusted_rand_score(labels, clusters))

# map each cluster to the digit that appears most in it
cluster_to_digit = np.zeros(n_clusters, dtype=int)
for c in range(n_clusters):
  cluster_to_digit[c] = np.bincount(labels[clusters == c], minlength=10).argmax()
  print(f"Cluster {c}: {np.sum(clusters == c)} points, mostly digit {cluster_to_digit[c]}")

mapped = cluster_to_digit[clusters]
print("Accuracy if each cluster is labeled by its majority digit:", np.mean(mapped == labels))


# 3D plots: colored by cluster vs colored by true digit
fig = plt.figure(figsize=(14, 6), layout="constrained")

ax1 = fig.add_subplot(1, 2, 1, projection="3d")
sc1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=clusters, cmap="tab10", s=8)
centers = kmeans.cluster_centers_
ax1.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c="black", marker="x", s=80)
ax1.set_title("KMeans Clusters (k=10)")
ax1.set_xlabel("PC1")
ax1.set_ylabel("PC2")
ax1.set_zlabel("PC3")
fig.colorbar(sc1, ax=ax1, label="Cluster", shrink=0.6)

ax2 = fig.add_subplot(1, 2, 2, projection="3d")
sc2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=labels, cmap="tab10", s=8)
ax2.set_title("True Digit Labels")
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_zlabel("PC3")
fig.colorbar(sc2, ax=ax2, label="Digit", shrink=0.6)

fig.suptitle("Digits Projected onto First 3 Principal Components", fontsize=16)
plt.show()


# 3D plot: correct vs incorrect classifications (cluster majority digit vs true digit)
correct = mapped == labels

fig = plt.figure(figsize=(8, 7), layout="constrained")
ax = fig.add_subplot(projection="3d")
ax.scatter(X_pca[correct, 0], X_pca[correct, 1], X_pca[correct, 2],
           c="tab:blue", s=8, alpha=0.5, label=f"Correct ({correct.sum()})")
ax.scatter(X_pca[~correct, 0], X_pca[~correct, 1], X_pca[~correct, 2],
           c="tab:red", s=12, label=f"Incorrect ({(~correct).sum()})")
ax.set_title("KMeans Classification Errors in PCA Space")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.legend()
plt.show()
