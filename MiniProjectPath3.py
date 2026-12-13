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
  get_confusion_matrix(model_results, y_test, graph=show, title=f"{name} Confusion Matrix")

  all_num = [0,1,2,3,4,5,6,7,8,9]
  samp_images, samp_numbers_labels = dataset_searcher(all_num, X_test, y_test)
  samp_images_flat = samp_images.reshape(samp_images.shape[0], -1)

  samp_pred = model.predict(samp_images_flat)
  if show:
    print_numbers(samp_images, samp_pred, title=f"{name} Example Predictions")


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


#Part 12-13
#Denoise the poisoned training data, X_train_poison. 
#hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
#When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
#So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64

# Used https://scikit-learn.org/stable/auto_examples/decomposition/plot_kernel_pca.html
# and https://scikit-learn.org/stable/auto_examples/applications/plot_digits_denoising.html

# I used the sk learn example as a starting point for these parameter vals

# visually check denoise
# print_numbers(X_train_denoise[0:10, :, :], y_train[0:10])
#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
#Explain how the model performances changed after the denoising process.

print("Denoise:")
train_and_eval(model_1, X_train_denoise, y_train, X_test, y_test, "Gaussian (Denoised)")
train_and_eval(model_2, X_train_denoise, y_train, X_test, y_test, "KNN (Denoised)")
train_and_eval(model_3, X_train_denoise, y_train, X_test, y_test, "MLP (Denoised)")

#Part 16
# AI-assisted investigation (Comparing Linear PCA )

# Maybe add a convolutional neural net?
