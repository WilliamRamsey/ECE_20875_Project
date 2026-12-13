from MiniProjectPath3 import dataset_searcher, print_numbers
from sklearn.decomposition import KernelPCA, PCA
import numpy as np
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# initialization
rng = np.random.RandomState(1)
digits = datasets.load_digits()
images = digits.images
labels = digits.target
print(images.shape)

# Get our training data
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.6, shuffle=False)
# Poison the training data
noise_scale = 10
poison = rng.normal(scale=noise_scale, size=X_train.shape)
X_train_poison = X_train + poison

# learn normalization on the noised data and fit both on it.
# actually normalized seperately. This does make the actual marked lower


"""
William Authored Func
X_train poision: (N, 8, 8) images. unnormalized with posion
y_train: (N,) labels
returns: (N,) list of sklearn pca object
"""
def learn_kernel_pca_basis(X_train_poison, y_train):
    poisioned_scaler = StandardScaler()
    X_train_poison_norm = poisioned_scaler.fit_transform(X_train_poison.reshape(len(X_train_poison), -1))
    # [N, 64] normalized

    # unposioned_scaler = StandardScaler()
    # X_train_unposioned = unposioned_scaler.fit_transform(X_train.reshape(len(X_train), -1))

    # learn a linear pca on each class and denoise with the classes pca.
    class_PCA = []
    for i in range(10):
        i_features = X_train_poison_norm[y_train==i]
        pca = KernelPCA(
            n_components=8,
            kernel="rbf",
            gamma=1e-3,
            fit_inverse_transform=True,
            alpha=5e-3,
            random_state=42,
        )
        pca.fit(i_features)
        class_PCA.append(pca)

    return class_PCA, poisioned_scaler, X_train_poison_norm

"""
William Authored Func
X_train poision: (N, 8, 8) images. unnormalized with posion
y_train: (N,) labels
returns: (N,) list of sklearn pca object
"""
def learn_linear_pca_basis(X_train_poison, y_train):
    poisioned_scaler = StandardScaler()
    X_train_poison_norm = poisioned_scaler.fit_transform(X_train_poison.reshape(len(X_train_poison), -1))
    # [N, 64] normalized

    # unposioned_scaler = StandardScaler()
    # X_train_unposioned = unposioned_scaler.fit_transform(X_train.reshape(len(X_train), -1))

    # learn a linear pca on each class and denoise with the classes pca.
    class_PCA = []
    for i in range(10):
        i_features = X_train_poison_norm[y_train==i]
        pca = PCA(n_components=2, random_state=42)
        pca.fit(i_features)
        class_PCA.append(pca)

    return class_PCA, poisioned_scaler, X_train_poison_norm


# test denoising
# example_X_train, example_y_train = dataset_searcher([2, 0, 8, 7, 5], X_train_poison_norm.reshape(-1, 8, 8), y_train)
# print(example_X_train.shape)
# print_numbers(example_X_train, example_y_train)

"""
noisy_features: (64,) one image or (N, 64) batch of normalized features.
                8x8 images are flattened automatically.
class_id: int for one image, or (N,) array of labels for a batch.
pca: list of fitted PCAs, pca[c] was fit only on class c.
returns: denoised features, same shape as noisy_features.
"""
# claude authored function
def denoise(noisy_features, class_id, pca):
    X = np.asarray(noisy_features, dtype=float)
    shape = X.shape
    X = X.reshape(1, -1) if X.ndim == 1 or X.shape == (8, 8) else X.reshape(len(X), -1)
    ids = np.broadcast_to(np.atleast_1d(class_id), (len(X),))

    out = np.empty_like(X)
    for c in np.unique(ids):
        mask = ids == c
        # project onto class c's top components, then map back to pixel space
        out[mask] = pca[c].inverse_transform(pca[c].transform(X[mask]))
    return out.reshape(shape)


# try linear PCA
class_PCA, poisioned_scaler, X_train_poison_norm = learn_linear_pca_basis(X_train_poison, y_train)

# denoise the whole training set, each image with its own class's PCA,
# then undo the normalization to get back to the 0-16 pixel scale
X_train_class_denoise = poisioned_scaler.inverse_transform(
    denoise(X_train_poison_norm, y_train, class_PCA)).reshape(-1, 8, 8)
print_numbers(X_train_class_denoise[0:10], y_train[0:10], title = "Linear")

# try kernel PCA
class_PCA, poisioned_scaler, X_train_poison_norm = learn_kernel_pca_basis(X_train_poison, y_train)

# denoise the whole training set, each image with its own class's PCA,
# then undo the normalization to get back to the 0-16 pixel scale
X_train_class_denoise = poisioned_scaler.inverse_transform(
    denoise(X_train_poison_norm, y_train, class_PCA)).reshape(-1, 8, 8)
print_numbers(X_train_class_denoise[0:10], y_train[0:10], title="Kernel")