import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from PIL import Image

# Load dataset
digits = load_digits()
X, y = digits.data, digits.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train lightweight model
model = LogisticRegression(max_iter=3000)
model.fit(X_train, y_train)

print("Model accuracy:", accuracy_score(y_test, model.predict(X_test)))

# Load handwritten image
original_img = Image.open("digit.png").convert("L")

# Resize for model
processed_img = original_img.resize((8, 8))

# Convert to numpy
processed_img = np.array(processed_img)

# Invert & normalize to 0–16
processed_img = 255 - processed_img
processed_img = (processed_img / 255.0) * 16

# Remove noise
processed_img[processed_img < 2] = 0

# Reshape for prediction
input_img = processed_img.reshape(1, -1)

# Predict
prediction = model.predict(input_img)
print("Predicted digit:", prediction[0])

# 🔹 SHOW BOTH IMAGES CLEARLY
plt.figure(figsize=(6, 3))

plt.subplot(1, 2, 1)
plt.imshow(original_img, cmap="gray")
plt.title("Your Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(processed_img, cmap="gray")
plt.title(f"Model Sees (8×8)\nPredicted: {prediction[0]}")
plt.axis("off")

plt.tight_layout()
plt.show()
