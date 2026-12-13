#MiniProjectPath3
import numpy as np
import matplotlib.pyplot as plt
# Import datasets, classifiers and performance metrics
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
#import models
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
# denoiser
from sklearn.decomposition import KernelPCA, PCA
from scipy import stats
from matplotlib.ticker import PercentFormatter
from sklearn.preprocessing import MinMaxScaler, StandardScaler

rng = np.random.RandomState(1)
digits = datasets.load_digits()
images = digits.images
labels = digits.target
print(images.shape)

#Get our training data
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.6, shuffle=False)
print(X_test.shape)

# investigating training data
def investigate_data():
  print(y_train)
  
  print(X_train[0, :,:])
  print(X_train.shape)
  plt.imshow(X_train[0, :,:])
  print(np.max(X_train))
  plt.show()



"""
X_train: [n_imgs, 8, 8], ints 0 to 16
X_test: [n_imgs, 8, 8], ints 0 to 16
y_train: [n_imgs], ints representing classes 0 to 9
"""


# My assumption: one image per passed class
# in [2, 0, 8, 7, 5]
# returns
# labels: [2, 0, 8, 7, 5] with coorisponding images in the same order
# in [2, 2, 2, 2]
# returns the first 4 occurences of 2
def dataset_searcher(number_list, images, labels):
  #insert code that when given a list of integers, will find the labels and images
  # nand put them all in numpy arrary (at the same time, as training and testing data)
  
  # mask = np.isin(labels, number_list)
  # return images[mask], labels[mask]

  out_images = np.zeros((len(number_list), 8, 8))
  out_labels = np.full(len(number_list), -1)

  seen = [] # list of used indexes

  for j in range(len(number_list)):
    # find first occurance of number in labels
    for i in range(len(labels)):
      if labels[i] == number_list[j] and i not in seen:
        seen.append(i)
        out_images[j, :, :] = images[i, :, :]
        out_labels[j] = labels[i]
        break

  # returns -1 and zeros otherwise

  return out_images, out_labels


# displays images in rows of 6 centered.
def print_numbers(images, labels, max_images = 36, num_cols = 5, title = None):
  
  #insert code that when given images and labels (of numpy arrays)
  #the code will plot the images and their labels in the title.

  # I am going to do the first 50
  # 16:10 => 26
  images = np.asarray(images)
  labels = np.asarray(labels)

  # show up to 36 images or the number of images passed
  max_show = min((max_images, len(labels)))

  images = images[:max_show, :, :]
  labels = labels[:max_show]

  n_cols = num_cols
  n_rows = int(np.ceil(max_show / n_cols)) # divides down to 1

  fig, axs = plt.subplots(n_rows, n_cols, layout="constrained", squeeze=False)
  if title is not None:
    fig.suptitle(title, fontsize=16)

  for i in range(len(labels)):
    
    row = int(np.floor(i / n_cols)) # zero indexed
    col = i % n_cols
    axs[row, col].imshow(images[i, :, :])
    axs[row, col].set_title(labels[i], fontsize=14)
    axs[row, col].axis("off")


  # plt.tight_layout()
  plt.show()

# Claude authored function
def get_confusion_matrix(predicted, true, n_classes = 10, graph = False, title = "Confusion Matrix"):
  conf = np.zeros((n_classes, n_classes), dtype=int)
  # rows are predictions, cols are true classes

  predicted = np.asarray(predicted)
  true = np.asarray(true)

  for p, t in zip(predicted, true):
    conf[p, t] += 1

  if graph:
    fig, ax = plt.subplots(layout="constrained")
    im = ax.imshow(conf, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xlabel("True class")
    ax.set_ylabel("Predicted class")
    ax.set_title(title)

    # write the count in each cell, white text on dark cells
    thresh = conf.max() / 2
    for i in range(n_classes):
      for j in range(n_classes):
        ax.text(j, i, conf[i, j], ha="center", va="center",
                color="white" if conf[i, j] > thresh else "black")

    plt.show()

  return conf


def OverallAccuracy(results, actual_values):
  #Calculate the overall accuracy of the model (out of the predicted labels, how many were correct?)
  # print(actual_values == results)
  return np.mean(actual_values == results)


# Claude authored function
# Wald confidence interval for the true test accuracy, from a confusion matrix
# each test sample is a Bernoulli trial (correct / incorrect), so by the CLT
# p_hat ~ Normal(p, sqrt(p(1-p)/N)) and the CI is p_hat +/- z* * SE
def confidence_interval(conf, confidence = 0.95, graph = False, title = "Accuracy Confidence Interval"):
  conf = np.asarray(conf)
  N = conf.sum()                   # total test samples
  p_hat = np.trace(conf) / N       # sample proportion correct

  sd = np.sqrt(p_hat * (1 - p_hat))   # SD of a single correct/incorrect outcome
  se = sd / np.sqrt(N)                # standard error of p_hat
  z = stats.norm.ppf(1 - (1 - confidence) / 2)   # 1.96 for 95%

  lower = p_hat - z * se
  upper = p_hat + z * se

  # normal approximation is reasonable when there are at least 10 successes and 10 failures
  if N * p_hat < 10 or N * (1 - p_hat) < 10:
    print(f"Warning: N*p_hat or N*(1-p_hat) < 10, normal approximation may be poor for {title}")

  if graph:
    x = np.linspace(p_hat - 4 * se, p_hat + 4 * se, 500)
    y = stats.norm.pdf(x, p_hat, se)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(x, y, color="tab:blue")
    inside = (x >= lower) & (x <= upper)
    ax.fill_between(x[inside], y[inside], color="tab:blue", alpha=0.3,
                    label=f"{confidence:.0%} CI [{lower:.2%}, {upper:.2%}]")
    ax.axvline(p_hat, color="black", linestyle="--", label=f"Sample accuracy {p_hat:.2%}")
    ax.axvline(lower, color="tab:red", linestyle=":")
    ax.axvline(upper, color="tab:red", linestyle=":")

    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("Test accuracy")
    ax.set_ylabel("Probability density")
    ax.set_title(f"{title} (N = {N}, SE = {se:.2%})")
    ax.legend()
    plt.show()

  return p_hat, lower, upper


# Clause authored function
# plots several models' accuracy distributions on one set of axes
# p_hats, highs, lows are lists from confidence_interval, e.g. [p1, p2, p3], [h1, h2, h3], [l1, l2, l3]
# confidence must match what was used in confidence_interval (needed to recover each SE)
def compare_confidence_intervals(p_hats, highs, lows, names = None, confidence = 0.95,
                                 title = "Model Accuracy Confidence Intervals"):
  p_hats = np.asarray(p_hats)
  # sort each pair so a swapped high/low still works (a negative SE would make every pdf value NaN)
  highs, lows = np.maximum(highs, lows), np.minimum(highs, lows)
  if names is None:
    names = [f"Model {i + 1}" for i in range(len(p_hats))]

  # CI width = 2 * z * SE, so SE = (high - low) / (2z)
  z = stats.norm.ppf(1 - (1 - confidence) / 2)
  ses = (highs - lows) / (2 * z)

  # x range covers every curve out to 4 SE
  x = np.linspace(np.min(p_hats - 4 * ses), np.max(p_hats + 4 * ses), 1000)

  fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
  for i in range(len(p_hats)):
    color = plt.cm.tab10(i)
    y = stats.norm.pdf(x, p_hats[i], ses[i])
    ax.plot(x, y, color=color,
            label=f"{names[i]}: {p_hats[i]:.2%} [{lows[i]:.2%}, {highs[i]:.2%}]")
    inside = (x >= lows[i]) & (x <= highs[i])
    ax.fill_between(x[inside], y[inside], color=color, alpha=0.25)
    ax.axvline(p_hats[i], color=color, linestyle="--", linewidth=1)

  ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
  ax.set_xlabel("Test accuracy")
  ax.set_ylabel("Probability density")
  ax.set_title(f"{title} ({confidence:.0%} CI shaded)")
  ax.legend()
  plt.show()




def train_and_eval(model, X_train, y_train, X_test, y_test, name, show=False):
  # flatten
  train_features_reshaped = X_train.reshape(X_train.shape[0], -1)
  test_features_reshaped = X_test.reshape(X_test.shape[0], -1)

  model.fit(train_features_reshaped, y_train)
  model_results = model.predict(test_features_reshaped)

  Model_Overall_Accuracy = OverallAccuracy(model_results, y_test)
  print(f"The overall results of the {name} model is " + str(Model_Overall_Accuracy))
  # claude authored: keep the confusion matrix so it can be returned
  conf = get_confusion_matrix(model_results, y_test, graph=show, title=f"{name} Confusion Matrix")

  all_num = [0,1,2,3,4,5,6,7,8,9]
  samp_images, samp_numbers_labels = dataset_searcher(all_num, X_test, y_test)
  samp_images_flat = samp_images.reshape(samp_images.shape[0], -1)

  samp_pred = model.predict(samp_images_flat)
  if show:
    print_numbers(samp_images, samp_pred, title=f"{name} Example Predictions")

  # claude authored: return the confusion matrix for confidence intervals
  return conf


"""
William Authored Func
X_train poision: (N, 8, 8) images. unnormalized with posion
y_train: (N,) labels
returns: (N,) list of sklearn pca object
# Used https://scikit-learn.org/stable/auto_examples/decomposition/plot_kernel_pca.html
# and https://scikit-learn.org/stable/auto_examples/applications/plot_digits_denoising.html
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
# Used https://scikit-learn.org/stable/auto_examples/decomposition/plot_kernel_pca.html
# and https://scikit-learn.org/stable/auto_examples/applications/plot_digits_denoising.html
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


#Part 1 -- 
class_numbers = [2,0,8,7,5]
class_number_images , class_number_labels = dataset_searcher(class_numbers, images, labels)

#Part 2 -- 
# print_numbers(class_number_images , class_number_labels)


model_1 = GaussianNB()

#however, before we fit the model we need to change the 8x8 image data into 1 dimension
# so instead of having the Xtrain data beign of shape 718 (718 images) by 8 by 8
# the new shape would be 718 by 64
X_train_reshaped = X_train.reshape(X_train.shape[0], -1)
X_test_reshaped = X_test.reshape(X_test.shape[0], -1) # flatten

#Now we can fit the model
model_1.fit(X_train_reshaped, y_train)


#Part 3 Calculate model1_results using model_1.predict() -- 
model1_results = model_1.predict(X_test_reshaped)

# Part 4 --
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1_Overall_Accuracy))
model1_conf = get_confusion_matrix(model1_results, y_test, graph=False, title="Gaussian NB Confusion Matrix")


#Part 5 --
# I read this part of the readme as wanting to verify one of each of the test items
# these same sample images are used across all 3 models as the sample classifiers
all_num = [0,1,2,3,4,5,6,7,8,9]
samp_images, samp_numbers_labels = dataset_searcher(all_num, X_test, y_test)
samp_images_flat = samp_images.reshape(samp_images.shape[0], -1)

samp_gauss_pred = model_1.predict(samp_images_flat)
# print_numbers(samp_images, samp_gauss_pred, title="Gaussian Example Predictions")



#Part 6 --
#Repeat for K Nearest Neighbors
model_2 = KNeighborsClassifier(n_neighbors=10)
# train
model_2.fit(X_train_reshaped, y_train)
# predict all test
model2_results = model_2.predict(X_test_reshaped)

# total accuracy
# **also do a confusion matrix to evaluate accuracy more rigourously in report**
Model2_Overall_Accuracy = OverallAccuracy(model2_results, y_test)
print("The overall results of the KNN model is " + str(Model2_Overall_Accuracy))
model2_conf = get_confusion_matrix(model2_results, y_test, graph=False, title="KNN Confusion Matrix")

# small sample
samp_knn_pred = model_2.predict(samp_images_flat)
# print_numbers(samp_images, samp_knn_pred, title="KNN Example Predictions")



#Repeat for the MLP Classifier
# fitting
model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_reshaped, y_train)
# predict
model3_results = model_3.predict(X_test_reshaped)

# total accuracy
# **also do a confusion matrix to evaluate accuracy more rigourously in report**
Model3_Overall_Accuracy = OverallAccuracy(model3_results, y_test)
print("The overall results of the MLP model is " + str(Model3_Overall_Accuracy))
model3_conf = get_confusion_matrix(model3_results, y_test, graph=False, title="MLP Confusion Matrix")

# small test example
samp_mlp_pred = model_3.predict(samp_images_flat)
# print_numbers(samp_images, samp_mlp_pred, title="MLP Example Predictions")

p_hat = np.zeros(3)
high = np.zeros(3)
low = np.zeros(3)
p_hat[0], low[0], high[0] = confidence_interval(model1_conf, graph=False, title="Gaussian NB")
p_hat[1], low[1], high[1] = confidence_interval(model2_conf, graph=False, title="KNN")
p_hat[2], low[2], high[2] = confidence_interval(model3_conf, graph=False, title="MLP")
# compare_confidence_intervals(p_hat, high, low, ["Gaussian NB", "KNN", "MLP"])


#Part 8 --
#Poisoning
# Code for generating poison data. There is nothing to change here.
noise_scale = 10

poison = rng.normal(scale=noise_scale, size=X_train.shape)
X_train_poison = X_train + poison

# ** SHOW NOISE VISUALLY **

#Part 9-11
#Determine the performance of the 3 models but with the poisoned training data X_train_poison and y_train instead of X_train and y_train
# weird that we don't test on poision
"""
X_train_poison_reshaped = X_train.reshape(X_train.shape[0], -1)
X_test_poison_reshaped = X_test.reshape(X_test.shape[0], -1) # flatten
model_1.fit(X_train_poison_reshaped, y_train)
model_2.fit(X_train_poison_reshaped, y_train)
model_3.fit(X_train_poison_reshaped, y_train)
"""

# example of poisioning
class_numbers = [2,0,8,7,5]
example_noise , example_noise_labels = dataset_searcher(class_numbers, X_train_poison, y_train)
# print_numbers(example_noise, example_noise_labels)

print("Noise:")
# training models
"""
train_and_eval(model_1, X_train_poison, y_train, X_test, y_test, "Gaussian (Noisy)")
train_and_eval(model_2, X_train_poison, y_train, X_test, y_test, "KNN (Noisy)")
train_and_eval(model_3, X_train_poison, y_train, X_test, y_test, "MLP (Noisy)")
"""

# claude authored: 95% confidence intervals for the test accuracy of each model
# trained on the noisy data (used in the Noisy row of Table 3)
noisy_confs = [
  train_and_eval(model_1, X_train_poison, y_train, X_test, y_test, "Gaussian (Noisy)"),
  train_and_eval(model_2, X_train_poison, y_train, X_test, y_test, "KNN (Noisy)"),
  train_and_eval(model_3, X_train_poison, y_train, X_test, y_test, "MLP (Noisy)"),
]
noisy_names = ["Gaussian NB", "KNN", "MLP"]
noisy_p_hat = np.zeros(3)
noisy_low = np.zeros(3)
noisy_high = np.zeros(3)
for i, (conf, name) in enumerate(zip(noisy_confs, noisy_names)):
  noisy_p_hat[i], noisy_low[i], noisy_high[i] = confidence_interval(conf, graph=False, title=f"{name} (Noisy)")
  print(f"{name} (Noisy): {noisy_p_hat[i]:.1%}  95% CI [{noisy_low[i]:.1%}, {noisy_high[i]:.1%}]")
# compare_confidence_intervals(noisy_p_hat, noisy_high, noisy_low, noisy_names,
#                              title="Noisy Model Accuracy Confidence Intervals")


#Part 12-13
#Denoise the poisoned training data, X_train_poison. 
#hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
#When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
#So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64

class_PCA, poisioned_scaler, X_train_poison_norm = learn_kernel_pca_basis(X_train_poison, y_train)

X_train_denoise = poisioned_scaler.inverse_transform(
    denoise(X_train_poison_norm, y_train, class_PCA)).reshape(-1, 8, 8)
example_kernel_denoise, example_kernel_denoise_labels = dataset_searcher([2, 0, 8, 7, 5], X_train_denoise, y_train)
print_numbers(example_kernel_denoise, example_kernel_denoise_labels, title = "Kernel Denoised Digits")


# visually check denoise
# print_numbers(X_train_denoise[0:10, :, :], y_train[0:10])
#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
#Explain how the model performances changed after the denoising process.

print("Kernel PCA Denoise:")
train_and_eval(model_1, X_train_denoise, y_train, X_test, y_test, "Gaussian (Denoised)")
train_and_eval(model_2, X_train_denoise, y_train, X_test, y_test, "KNN (Denoised)")
train_and_eval(model_3, X_train_denoise, y_train, X_test, y_test, "MLP (Denoised)")

#Part 16
# AI-assisted investigation (Comparing Linear PCA)
class_PCA, poisioned_scaler, X_train_poison_norm = learn_linear_pca_basis(X_train_poison, y_train)

X_train_denoise = poisioned_scaler.inverse_transform(
    denoise(X_train_poison_norm, y_train, class_PCA)).reshape(-1, 8, 8)
example_kernel_denoise, example_kernel_denoise_labels = dataset_searcher([2, 0, 8, 7, 5], X_train_denoise, y_train)
print_numbers(example_kernel_denoise, example_kernel_denoise_labels, title = "Linear PCA Denoised Digits")

print("Linear PCA Denoise:")
train_and_eval(model_1, X_train_denoise, y_train, X_test, y_test, "Gaussian (Linear Denoised)")
train_and_eval(model_2, X_train_denoise, y_train, X_test, y_test, "KNN (Linear Denoised)")
train_and_eval(model_3, X_train_denoise, y_train, X_test, y_test, "MLP (Linear Denoised)")


# Part 16 #2: convolutional nerual network.

# Question: How does a convolutional neural network perform on classifying clean, noisy,
# kernel PCA denoised, and linear PCA denoised digits?
# No deep learning framework (torch / tensorflow) is installed, so this is a small CNN
# written in numpy. It has the same fit / predict interface as the sklearn models, so it
# works with train_and_eval, get_confusion_matrix, and confidence_interval.
#
# Architecture (input 1x8x8, pixels scaled to [0, 1] by dividing by the max value 16):
#   conv 3x3, 16 filters, padding 1 -> ReLU -> 2x2 max pool   => 16x4x4
#   conv 3x3, 32 filters, padding 1 -> ReLU -> 2x2 max pool   => 32x2x2
#   flatten (128) -> dense 10 -> softmax
# Trained with cross entropy loss, Adam, and L2 weight decay.
# Hyperparameters were picked up front and NOT tuned on the test set.

# claude authored functions
def _im2col(x, k=3, pad=1):
  # (N, C, H, W) -> (N*H*W, C*k*k): one row per output pixel, holding its k x k window
  N, C, H, W = x.shape
  xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
  win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))  # N,C,H,W,k,k
  return win.transpose(0, 2, 3, 1, 4, 5).reshape(N * H * W, C * k * k)

def _col2im(dcols, shape, k=3, pad=1):
  # inverse of _im2col for gradients: add each window's gradient back onto its pixels
  N, C, H, W = shape
  d = dcols.reshape(N, H, W, C, k, k).transpose(0, 3, 1, 2, 4, 5)  # N,C,H,W,k,k
  dxp = np.zeros((N, C, H + 2 * pad, W + 2 * pad))
  for i in range(k):
    for j in range(k):
      dxp[:, :, i:i + H, j:j + W] += d[:, :, :, :, i, j]
  return dxp[:, :, pad:pad + H, pad:pad + W]

def _conv_forward(x, W, b):
  N, C, H, Wd = x.shape
  F = W.shape[0]
  cols = _im2col(x)
  out = cols @ W.reshape(F, -1).T + b
  return out.reshape(N, H, Wd, F).transpose(0, 3, 1, 2), cols

def _conv_backward(dout, cols, x_shape, W):
  F = W.shape[0]
  d = dout.transpose(0, 2, 3, 1).reshape(-1, F)
  dW = (d.T @ cols).reshape(W.shape)
  db = d.sum(axis=0)
  dx = _col2im(d @ W.reshape(F, -1), x_shape)
  return dx, dW, db

def _pool_forward(x):
  # 2x2 max pool, stride 2
  N, C, H, W = x.shape
  r = x.reshape(N, C, H // 2, 2, W // 2, 2)
  out = r.max(axis=(3, 5))
  mask = (r == out[:, :, :, None, :, None]).astype(float)
  mask /= mask.sum(axis=(3, 5), keepdims=True)  # split the gradient evenly on ties
  return out, mask

def _pool_backward(dout, mask):
  N, C, h, _, w, _ = mask.shape
  return (mask * dout[:, :, :, None, :, None]).reshape(N, C, h * 2, w * 2)


class CNNClassifier:
  def __init__(self, n_filters=(16, 32), epochs=40, batch_size=32, lr=3e-3,
               weight_decay=1e-4, random_state=0):
    self.n_filters = n_filters
    self.epochs = epochs
    self.batch_size = batch_size
    self.lr = lr
    self.weight_decay = weight_decay
    self.random_state = random_state

  def _prep(self, X):
    # accepts (N, 8, 8) images or (N, 64) flattened features
    return np.asarray(X, dtype=float).reshape(-1, 1, 8, 8) / 16.0

  def _init_params(self):
    rng = np.random.RandomState(self.random_state)
    F1, F2 = self.n_filters
    # He initialization for the ReLU layers
    self.params = {
      "W1": rng.randn(F1, 1, 3, 3) * np.sqrt(2 / 9),         "b1": np.zeros(F1),
      "W2": rng.randn(F2, F1, 3, 3) * np.sqrt(2 / (9 * F1)), "b2": np.zeros(F2),
      "W3": rng.randn(F2 * 4, 10) * np.sqrt(1 / (F2 * 4)),   "b3": np.zeros(10),
    }

  def _forward(self, x):
    p = self.params
    a1, c1 = _conv_forward(x, p["W1"], p["b1"]); r1 = np.maximum(a1, 0); p1, m1 = _pool_forward(r1)
    a2, c2 = _conv_forward(p1, p["W2"], p["b2"]); r2 = np.maximum(a2, 0); p2, m2 = _pool_forward(r2)
    f = p2.reshape(len(x), -1)
    logits = f @ p["W3"] + p["b3"]
    cache = (x, a1, c1, m1, p1, a2, c2, m2, p2, f)
    return logits, cache

  def _loss_and_grads(self, x, y):
    p = self.params
    logits, (x, a1, c1, m1, p1, a2, c2, m2, p2, f) = self._forward(x)
    # softmax cross entropy
    z = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    n = len(x)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    loss += 0.5 * self.weight_decay * sum((p[k] ** 2).sum() for k in ("W1", "W2", "W3"))

    g = {}
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1
    dlogits /= n
    g["W3"] = f.T @ dlogits; g["b3"] = dlogits.sum(axis=0)
    dp2 = (dlogits @ p["W3"].T).reshape(p2.shape)
    da2 = _pool_backward(dp2, m2) * (a2 > 0)
    dp1, g["W2"], g["b2"] = _conv_backward(da2, c2, p1.shape, p["W2"])
    da1 = _pool_backward(dp1, m1) * (a1 > 0)
    _, g["W1"], g["b1"] = _conv_backward(da1, c1, x.shape, p["W1"])
    for k in ("W1", "W2", "W3"):
      g[k] += self.weight_decay * p[k]
    return loss, g

  def fit(self, X, y):
    x = self._prep(X)
    y = np.asarray(y)
    self._init_params()
    rng = np.random.RandomState(self.random_state)
    # Adam optimizer state
    m = {k: np.zeros_like(v) for k, v in self.params.items()}
    v = {k: np.zeros_like(v) for k, v in self.params.items()}
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    self.loss_curve_ = []
    for epoch in range(self.epochs):
      order = rng.permutation(len(x))
      epoch_loss = 0
      for s in range(0, len(x), self.batch_size):
        idx = order[s:s + self.batch_size]
        loss, g = self._loss_and_grads(x[idx], y[idx])
        epoch_loss += loss * len(idx)
        t += 1
        for k in self.params:
          m[k] = b1 * m[k] + (1 - b1) * g[k]
          v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
          m_hat = m[k] / (1 - b1 ** t)
          v_hat = v[k] / (1 - b2 ** t)
          self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
      self.loss_curve_.append(epoch_loss / len(x))
    return self

  def predict(self, X):
    logits, _ = self._forward(self._prep(X))
    return logits.argmax(axis=1)


def cnn_gradient_check(n=5, eps=1e-5, seed=0):
  # concrete check: compare backprop gradients against finite differences
  rng = np.random.RandomState(seed)
  cnn = CNNClassifier(n_filters=(4, 6), weight_decay=1e-3, random_state=seed)
  cnn._init_params()
  x = cnn._prep(rng.rand(n, 8, 8) * 16)
  y = rng.randint(0, 10, n)
  _, g = cnn._loss_and_grads(x, y)
  worst = 0
  for k, P in cnn.params.items():
    for _ in range(5):
      i = tuple(rng.randint(s) for s in P.shape)
      old = P[i]
      P[i] = old + eps; lp, _ = cnn._loss_and_grads(x, y)
      P[i] = old - eps; lm, _ = cnn._loss_and_grads(x, y)
      P[i] = old
      num = (lp - lm) / (2 * eps)
      rel = abs(num - g[k][i]) / max(1e-8, abs(num) + abs(g[k][i]))
      worst = max(worst, rel)
  return worst


print("CNN gradient check, worst relative error:", cnn_gradient_check())

# rebuild both denoised training sets (X_train_denoise above was overwritten by the linear run)
kernel_basis, kernel_scaler, kernel_norm = learn_kernel_pca_basis(X_train_poison, y_train)
X_train_kernel_denoise = kernel_scaler.inverse_transform(
    denoise(kernel_norm, y_train, kernel_basis)).reshape(-1, 8, 8)
linear_basis, linear_scaler, linear_norm = learn_linear_pca_basis(X_train_poison, y_train)
X_train_linear_denoise = linear_scaler.inverse_transform(
    denoise(linear_norm, y_train, linear_basis)).reshape(-1, 8, 8)

cnn_show = True  # set False to skip the figures
cnn_stages = [
  ("Clean", X_train),
  ("Noisy", X_train_poison),
  ("Kernel PCA Denoised", X_train_kernel_denoise),
  ("Linear PCA Denoised", X_train_linear_denoise),
]
cnn_example_images, cnn_example_labels = dataset_searcher([2, 0, 8, 7, 5], X_test, y_test)

cnn_results = []
for stage_name, X_stage in cnn_stages:
  cnn = CNNClassifier(random_state=0).fit(X_stage, y_train)
  cnn_pred = cnn.predict(X_test)  # always evaluated on the clean test set
  cnn_conf = get_confusion_matrix(cnn_pred, y_test, graph=cnn_show,
                                  title=f"CNN ({stage_name}) Confusion Matrix")
  cnn_p, cnn_low, cnn_high = confidence_interval(cnn_conf, title=f"CNN ({stage_name})")
  cnn_results.append((stage_name, cnn_p, cnn_low, cnn_high))
  print(f"The overall results of the CNN ({stage_name}) model is {OverallAccuracy(cnn_pred, y_test)}")
  if cnn_show:
    print_numbers(cnn_example_images, cnn.predict(cnn_example_images),
                  title=f"CNN ({stage_name}) Example Predictions")

print("\nCNN test accuracy by training data (N = %d test images)" % len(y_test))
print(f"{'Training Data':<22}{'Accuracy':>10}{'95% CI':>20}")
for stage_name, cnn_p, cnn_low, cnn_high in cnn_results:
  print(f"{stage_name:<22}{cnn_p:>10.1%}{f'[{cnn_low:.1%}, {cnn_high:.1%}]':>20}")

if cnn_show:
  compare_confidence_intervals([r[1] for r in cnn_results], [r[3] for r in cnn_results],
                               [r[2] for r in cnn_results], [r[0] for r in cnn_results],
                               title="CNN Accuracy Confidence Intervals")

# claude authored: 95% confidence intervals for the test accuracy of the Gaussian NB, KNN,
# and MLP models under all four training data conditions (same stages as the CNN above).
# Fresh models each time so nothing carries over between conditions.
ci_models = [
  ("Gaussian NB", lambda: GaussianNB()),
  ("KNN", lambda: KNeighborsClassifier(n_neighbors=10)),
  ("MLP", lambda: MLPClassifier(random_state=0)),
]
stage_ci = {}  # (stage, model) -> (p_hat, lower, upper)
for stage_name, X_stage in cnn_stages:
  for model_name, make_model in ci_models:
    conf = train_and_eval(make_model(), X_stage, y_train, X_test, y_test, f"{model_name} ({stage_name})")
    stage_ci[(stage_name, model_name)] = confidence_interval(conf, title=f"{model_name} ({stage_name})")

# claude authored: reuse the CNN intervals computed above (no need to retrain the CNNs)
for stage_name, cnn_p, cnn_low, cnn_high in cnn_results:
  stage_ci[(stage_name, "CNN")] = (cnn_p, cnn_low, cnn_high)
ci_model_names = [m for m, _ in ci_models] + ["CNN"]

print(f"\nTest accuracy and 95% CI by training data (N = {len(y_test)} test images)")
print(f"{'Training Data':<22}" + "".join(f"{m:>26}" for m in ci_model_names))
for stage_name, _ in cnn_stages:
  row = ""
  for model_name in ci_model_names:
    p, lo, hi = stage_ci[(stage_name, model_name)]
    row += f"{f'{p:.1%} [{lo:.1%}, {hi:.1%}]':>26}"
  print(f"{stage_name:<22}" + row)



