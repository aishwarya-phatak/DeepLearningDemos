import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

input_data = np.array([[0,0],[0,1],[1,0],[1,1]])
output = np.array([0,1,1,0])
model = Sequential()
model.add(Dense(8, input_dim=2,activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

#we have checked the model for 200, 500, 700,1000,1500
model.fit(input_data, output, epochs=1500)
print(model.predict(input_data))

