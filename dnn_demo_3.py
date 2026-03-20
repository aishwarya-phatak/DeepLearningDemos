import tensorflow as tf
from keras.src.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
import matplotlib.pyplot as plt
import numpy as np

#only for macOS users - add this
#also run this command in terminal pip install --upgrade certifi
import ssl; ssl._create_default_https_context = ssl._create_unverified_context

#dataset
mnistDataset = tf.keras.datasets.mnist
print(mnistDataset)

(x_train,y_train),(x_test,y_test) = mnistDataset.load_data()

#visualize your data
plt.imshow(x_train[0],cmap='gray')
plt.title('MNIST Training Set {}'.format(y_train[0]))
plt.show()

#data normalization
X_train = x_train / 255.0
X_test = x_test / 255.0

#model - sequential
model = Sequential()
model.add(Flatten(input_shape=(28,28)))
model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))

#output layer
model.add(Dense(32, activation='softmax'))

#compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

#train model
model.fit(X_train,y_train,epochs=10)

test_loss, test_acc = model.evaluate(X_test,y_test)
print('Test accuracy:', test_acc)
#predictions
predictions = model.predict(X_test)
print(predictions)

print("Predicted : ",np.argmax(predictions[0]))
print("Actual : ",(y_test[0]))