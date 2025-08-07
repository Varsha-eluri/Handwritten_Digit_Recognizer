import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model
import os

#  Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Preprocess the data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

#  Build the CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(100, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#  Train the model
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

#  Save the model
if not os.path.exists("model"):
    os.makedirs("model")
model.save("model/digit_model.h5")
print("✅ Model saved to model/digit_model.h5")

#  Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"✅ Test Accuracy: {test_acc:.4f}")

#  Predict and visualize a random digit
random_idx = np.random.randint(0, len(x_test))
sample_image = x_test[random_idx]
prediction = model.predict(sample_image.reshape(1, 28, 28, 1))
predicted_class = np.argmax(prediction)

# Plot and save image
plt.imshow(sample_image.reshape(28, 28), cmap='gray')
plt.title(f"Predicted: {predicted_class}")
plt.axis('off')

if not os.path.exists("output"):
    os.makedirs("output")
plt.savefig("output/prediction_sample.png")
plt.show()
