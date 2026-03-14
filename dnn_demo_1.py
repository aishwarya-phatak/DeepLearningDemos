from keras import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

study_hours = np.array([1,2,3,4,5,6,7,8,9,10,14,15,20,30,44,57,90])
print(study_hours.size)
result =np.array([0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1])
print(result.size)

model = Sequential()

# Hidden Layer
model.add(Dense(4, input_dim=1,activation='relu'))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

# Compile Model
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# Train Model
model.fit(study_hours, result, epochs=1500)

#Prediction
prediction = model.predict(np.array([13]))
print(prediction)

pr1 = model.predict(np.array([3.999]))
print(pr1)

pr2 = model.predict(np.array([50]))
print(pr2)