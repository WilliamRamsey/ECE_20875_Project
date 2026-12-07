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


rng = np.random.RandomState(1)
digits = datasets.load_digits()
images = digits.images
labels = digits.target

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
def print_numbers(images, labels, max_images = 36, num_cols = 5):
  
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
  print(n_rows, n_cols)

  fig, axs = plt.subplots(n_rows, n_cols, layout="constrained", squeeze=False)
  print(axs.shape)

  for i in range(len(labels)):
    
    row = int(np.floor(i / n_cols)) # zero indexed
    col = i % n_cols
    
    print(row, col)
    axs[row, col].imshow(images[i, :, :])
    axs[row, col].set_title(labels[i], fontsize=14)
    axs[row, col].axis("off")


  # plt.tight_layout()
  plt.show()


def get_confusion_matrix(predicted, true, n_classes = 10):
  conf = np.zeros((n_classes, n_classes))
  # rows are predictions, cols are true
  # for i in range(len()):
  pass


#Part 1 -- 
class_numbers = [2,0,8,7,5]
class_number_images , class_number_labels = dataset_searcher(class_numbers, images, labels)

#Part 2 -- 
print_numbers(class_number_images , class_number_labels)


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
print(model1_results[:10])
print(y_test[:10])

def OverallAccuracy(results, actual_values):
  #Calculate the overall accuracy of the model (out of the predicted labels, how many were correct?)
  # print(actual_values == results)
  return np.mean(actual_values == results)


# Part 4
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1_Overall_Accuracy))


#Part 5

# I read this part of the readme as wanting to verify one of each of the test items
# these same sample images are used across all 3 models as the sample classifiers
all_num = [0,1,2,3,4,5,6,7,8,9]
samp_images, samp_numbers_labels = dataset_searcher(all_num, X_test, y_test)
samp_images_flat = samp_images.reshape(samp_images.shape[0], -1)

samp_gauss_pred = model_1.predict(samp_images_flat)
print(samp_gauss_pred)
print(samp_images.shape)
print_numbers(samp_images, samp_gauss_pred)
# **also do a confusion matrix to evaluate accuracy more rigourously in report**


#Part 6
#Repeat for K Nearest Neighbors
model_2 = KNeighborsClassifier(n_neighbors=10)


#Repeat for the MLP Classifier
model_3 = MLPClassifier(random_state=0)


#Part 8
#Poisoning
# Code for generating poison data. There is nothing to change here.
noise_scale = 10.0
poison = rng.normal(scale=noise_scale, size=X_train.shape)

X_train_poison = X_train + poison


#Part 9-11
#Determine the performance of the 3 models but with the poisoned training data X_train_poison and y_train instead of X_train and y_train


#Part 12-13
#Denoise the poisoned training data, X_train_poison. 
#hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
#When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
#So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64

# X_train_denoised = # fill in the code here


#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
#Explain how the model performances changed after the denoising process.


#Part 16
#AI-assisted investigation
