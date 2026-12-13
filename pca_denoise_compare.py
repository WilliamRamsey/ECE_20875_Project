# 100% claude generated experiments. Not included in the final report
# Compare linear PCA denoising against Kernel PCA denoising on the poisoned training data
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA, KernelPCA
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# same data, split and poison as MiniProjectPath3.py
rng = np.random.RandomState(1)
digits = datasets.load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.images, digits.target, test_size=0.6, shuffle=False)

noise_scale = 20
poison = rng.normal(scale=noise_scale, size=X_train.shape)
X_train_poison = X_train + poison

flat = lambda X: X.reshape(len(X), -1)
X_test_flat = flat(X_test)
X_poison_flat = flat(X_train_poison)


def make_models():
  return {
    "Gaussian": GaussianNB(),
    "KNN": KNeighborsClassifier(n_neighbors=10),
    "MLP": MLPClassifier(random_state=0),
  }


def accuracies(X_train_flat):
  # train each model on the given training data, return test accuracy per model
  out = {}
  for name, model in make_models().items():
    model.fit(X_train_flat, y_train)
    out[name] = np.mean(model.predict(X_test_flat) == y_test)
  return out


def pca_denoise(X_flat, n_components):
  pca = PCA(n_components=n_components, random_state=0)
  return pca.inverse_transform(pca.fit_transform(X_flat)), pca


def kpca_denoise(X_flat, n_components):
  # same settings as MiniProjectPath3.py
  kpca = KernelPCA(n_components=n_components, kernel="rbf", gamma=1e-5,
                   fit_inverse_transform=True, alpha=5e-3, random_state=42)
  return kpca.inverse_transform(kpca.fit_transform(X_flat)), kpca


n_comp = 16
X_pca_flat, pca = pca_denoise(X_poison_flat, n_comp)
X_kpca_flat, _ = kpca_denoise(X_poison_flat, n_comp)

# accuracy summary
results = {
  "Clean": accuracies(flat(X_train)),
  "Noisy": accuracies(X_poison_flat),
  f"PCA ({n_comp})": accuracies(X_pca_flat),
  f"Kernel PCA ({n_comp})": accuracies(X_kpca_flat),
}
print(f"{'Training data':<20}" + "".join(f"{m:>10}" for m in make_models()))
for data_name, accs in results.items():
  print(f"{data_name:<20}" + "".join(f"{a:>10.1%}" for a in accs.values()))


# Visual 1: eigendigits (top principal components as 8x8 images)
# clean data vs noisy data: with noise this strong the noisy components are mostly noise
pca_clean = PCA(n_components=8, random_state=0).fit(flat(X_train))
fig, axs = plt.subplots(2, 8, figsize=(12, 3.8), layout="constrained")
for r, (row_name, p) in enumerate([("Clean", pca_clean), ("Noisy", pca)]):
  for i in range(8):
    ax = axs[r, i]
    ax.imshow(p.components_[i].reshape(8, 8), cmap="RdBu_r")
    ax.set_title(f"PC{i + 1} ({p.explained_variance_ratio_[i]:.1%})", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
  axs[r, 0].set_ylabel(row_name, fontsize=12)
fig.suptitle("Eigendigits: Top 8 Principal Components, Clean vs Noisy Training Data", fontsize=14)
plt.show()


# Visual 2: denoising comparison grid, same 10 digits through each method
idx = [int(np.where(y_train == d)[0][0]) for d in range(10)]
rows = [
  ("Clean", flat(X_train)),
  ("Noisy", X_poison_flat),
  ("PCA", X_pca_flat),
  ("Kernel PCA", X_kpca_flat),
]
fig, axs = plt.subplots(len(rows), 10, figsize=(12, 5.4), layout="constrained")
for r, (row_name, data) in enumerate(rows):
  for c, i in enumerate(idx):
    ax = axs[r, c]
    ax.imshow(data[i].reshape(8, 8), cmap="gray_r")
    ax.set_xticks([])
    ax.set_yticks([])
    if r == 0:
      ax.set_title(str(y_train[i]), fontsize=12)
    if c == 0:
      ax.set_ylabel(row_name, fontsize=12)
fig.suptitle(f"Denoising Comparison ({n_comp} components)", fontsize=14)
plt.show()


# Visual 3: accuracy vs number of components, PCA vs Kernel PCA for each model
comp_list = [2, 4, 8, 12, 16, 24, 32, 48, 64]
sweep = {"PCA": {m: [] for m in make_models()}, "Kernel PCA": {m: [] for m in make_models()}}
for k in comp_list:
  print(f"sweeping {k} components...")
  for method, fn in [("PCA", pca_denoise), ("Kernel PCA", kpca_denoise)]:
    accs = accuracies(fn(X_poison_flat, k)[0])
    for m, a in accs.items():
      sweep[method][m].append(a)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained", sharey=True)
for ax, m in zip(axs, make_models()):
  ax.plot(comp_list, sweep["PCA"][m], marker="o", label="PCA")
  ax.plot(comp_list, sweep["Kernel PCA"][m], marker="s", label="Kernel PCA")
  ax.axhline(results["Clean"][m], color="gray", linestyle="--", label="Clean training data")
  ax.axhline(results["Noisy"][m], color="gray", linestyle=":", label="Noisy, no denoising")
  ax.set_xscale("log", base=2)
  ax.set_xticks(comp_list)
  ax.set_xticklabels(comp_list)
  ax.set_title(m)
  ax.set_xlabel("Number of components")
  ax.grid(alpha=0.3)
axs[0].set_ylabel("Test accuracy")
handles, legend_labels = axs[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="outside lower center", ncol=4)
fig.suptitle("Denoising: Test Accuracy vs Number of Components", fontsize=14)
plt.show()
